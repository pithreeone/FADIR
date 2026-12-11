import math

import torch


class IRSDE:
    '''
    Mean-reverting SDE of IR-SDE.
    Let timestep t start from 1 to T, state t=0 is never used
    '''
    def __init__(self, max_sigma, T=100, sample_T=-1, schedule='cosine', eps=0.01, gamma=0, rho=0.0, device=None, **kwargs):
        self.T = T
        self.dt = 1 / T
        self.device = device
        self.max_sigma = max_sigma / 255 if max_sigma >= 1 else max_sigma
        self.sample_T = self.T if sample_T < 0 else sample_T
        self.sample_scale = self.T / self.sample_T
        self._initialize(self.max_sigma, self.sample_T, schedule, eps)
        self.gamma = gamma   # sampling noise scale (0 = deterministic D.S., 1 = stochastic S.S.)
        self.rho = rho       # trajectory-anchoring strength (0 = off)
        self.anchor = None   # regression-restorer prediction, set per-call in reverse_posterior

    def _initialize(self, max_sigma, T, schedule, eps=0.01):

        def linear_theta_schedule(timesteps):
            timesteps = timesteps + 1 # T from 1 to 100
            scale = 1000 / timesteps
            beta_start = scale * 0.0001
            beta_end = scale * 0.02
            return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)

        def cosine_theta_schedule(timesteps, s = 0.008):
            timesteps = timesteps + 2 # for truncating from 1 to -1
            steps = timesteps + 1
            x = torch.linspace(0, timesteps, steps, dtype=torch.float32)
            alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - alphas_cumprod[1:-1]
            return betas

        def get_sigmas(thetas):
            return torch.sqrt(max_sigma**2 * 2 * thetas)

        def get_sigma_bars(thetas_cumsum):
            return torch.sqrt(max_sigma**2 * (1 - torch.exp(-2 * thetas_cumsum * self.dt)))

        if schedule == 'cosine':
            thetas = cosine_theta_schedule(T)
        elif schedule == 'linear':
            thetas = linear_theta_schedule(T)
        else:
            raise NotImplementedError(f"Unknown schedule: {schedule}")

        sigmas = get_sigmas(thetas)
        thetas_cumsum = torch.cumsum(thetas, dim=0) - thetas[0] # for that thetas[0] is not 0
        self.dt = -1 / thetas_cumsum[-1] * math.log(eps)
        sigma_bars = get_sigma_bars(thetas_cumsum)

        self.thetas = thetas.to(self.device)
        self.sigmas = sigmas.to(self.device)
        self.thetas_cumsum = thetas_cumsum.to(self.device)
        self.sigma_bars = sigma_bars.to(self.device)

        self.mu = 0.
        self.model = None

    #####################################

    # set mu for different cases
    def set_mu(self, mu):
        self.mu = mu

    # set noise model for reverse process
    def set_model(self, model):
        self.model = model

    #####################################

    def mu_bar(self, x0, t):
        return self.mu + (x0 - self.mu) * torch.exp(-self.thetas_cumsum[t] * self.dt)

    def sigma_bar(self, t):
        return self.sigma_bars[t]

    def sde_reverse_drift(self, x, score, t):
        return (self.thetas[t] * (self.mu - x) - self.sigmas[t]**2 * score) * self.dt

    def reverse_sde_step_mean(self, x, score, t):
        return x - self.sde_reverse_drift(x, score, t)

    def get_score_from_noise(self, noise, t):
        return -noise / self.sigma_bar(t)

    def noise_fn(self, x, t, scale=1.0, **kwargs):
        # need to pre-set mu and the noise model
        return self.model(x, self.mu, t * scale, **kwargs)

    # optimum x_{t-1}
    def reverse_optimum_step(self, xt, x0, t):
        A = torch.exp(-self.thetas[t] * self.dt)
        B = torch.exp(-self.thetas_cumsum[t] * self.dt)
        C = torch.exp(-self.thetas_cumsum[t-1] * self.dt)

        term1 = A * (1 - C**2) / (1 - B**2)
        term2 = C * (1 - A**2) / (1 - B**2)

        return term1 * (xt - self.mu) + term2 * (x0 - self.mu) + self.mu

    def reverse_optimum_std(self, t):
        A = torch.exp(-2 * self.thetas[t] * self.dt)
        B = torch.exp(-2 * self.thetas_cumsum[t] * self.dt)
        C = torch.exp(-2 * self.thetas_cumsum[t-1] * self.dt)

        posterior_var = (1 - A) * (1 - C) / (1 - B)

        min_value = (1e-20 * self.dt).to(self.device)
        log_posterior_var = torch.log(torch.clamp(posterior_var, min=min_value))
        return (0.5 * log_posterior_var).exp() * self.max_sigma

    def reverse_posterior_step(self, xt, noise, t):
        gamma = self.gamma
        x0 = self.get_init_state_from_noise(xt, noise, t)
        # Trajectory anchoring: pull the predicted clean image toward the
        # regression-restorer prediction so the trajectory re-synthesizes texture
        # around the higher-fidelity estimate instead of drifting away from it
        # (rho=0 -> unchanged).
        if self.rho and self.anchor is not None:
            x0 = x0 + self.rho * (self.anchor - x0)
        mean = self.reverse_optimum_step(xt, x0, t)
        std = self.reverse_optimum_std(t)
        return mean + std * gamma * torch.randn_like(xt)

    def get_init_state_from_noise(self, xt, noise, t):
        A = torch.exp(self.thetas_cumsum[t] * self.dt)
        return (xt - self.mu - self.sigma_bar(t) * noise) * A + self.mu

    def reverse_posterior(self, xt, T=-1, **kwargs):
        """Controllable sampling from x_T: posterior steps with noise scale gamma."""
        T = self.sample_T if T < 0 else T

        # Regression-restorer prediction used as the trajectory anchor
        self.anchor = kwargs.get('reg_pred', None)

        x = xt.clone()
        for t in reversed(range(1, T + 1)):
            noise = self.noise_fn(x, t, self.sample_scale, **kwargs)
            x = self.reverse_posterior_step(x, noise, t)

        return x

    ################################################################

    # sample states for training
    def generate_random_states(self, x0, mu, timesteps=None, T_start=1, T_end=-1):
        x0 = x0.to(self.device)
        mu = mu.to(self.device)

        self.set_mu(mu)

        if timesteps is None:
            batch = x0.shape[0]
            T_end = self.T + 1 if T_end <= 1 else T_end + 1
            timesteps = torch.randint(T_start, T_end, (batch, 1, 1, 1)).long()
        state_mean = self.mu_bar(x0, timesteps)
        noises = torch.randn_like(state_mean)
        noise_level = self.sigma_bar(timesteps)
        noisy_states = noises * noise_level + state_mean

        return timesteps, noisy_states.to(torch.float32)

    def noise_state(self, tensor):
        return tensor + torch.randn_like(tensor) * self.max_sigma
