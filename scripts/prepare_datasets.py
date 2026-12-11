"""Download the public datasets and arrange them into the layout FADIR expects.

Nothing is redistributed: every file comes from the dataset authors' own hosts
(or the mirror they link to), so the original licenses and terms of use apply.

    python scripts/prepare_datasets.py                 # test sets only (~10 GB download, ~2.7 GB on disk)
    python scripts/prepare_datasets.py --split all     # + training and validation sets (~25 GB download)

Downloads go to <root>/_downloads and are deleted once extracted, unless
--keep-downloads is given. Finished steps are skipped on a re-run. If a host
refuses an automated download, the script prints the URL; save the file under
<root>/_downloads/ with the name shown and run the script again.

Extracting WED (training split only) needs a RAR extractor: bsdtar
(`conda install -c conda-forge libarchive`), unrar, or a 7z build with RAR support.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

import cv2
import numpy as np
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from generate_LQ import generate_LQ  # noqa: E402

BOX = "https://utexas.app.box.com/index.php?rm=box_download_shared_file&shared_name={}&file_id={}"
GDRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id={}"
OTS_SHARE = "25idwrsn890w03grdr6pls28cy38r91i"

# file name -> (URL, page to download it from by hand)
SOURCES = {
    # RESIDE, https://sites.google.com/view/reside-dehaze-datasets
    "SOTS.zip": (BOX.format("uqvnbfo68kns1210z5k5j17cvazavcd1", "f_766452360255"),
                 "https://sites.google.com/view/reside-dehaze-datasets/reside-standard"),
    "OTS_clear.zip": (BOX.format(OTS_SHARE, "f_778987136899"),
                      "https://sites.google.com/view/reside-dehaze-datasets/reside-%CE%B2"),
    "OTS_part1.zip": (BOX.format(OTS_SHARE, "f_779003478999"),
                      "https://sites.google.com/view/reside-dehaze-datasets/reside-%CE%B2"),
    "OTS_part2.zip": (BOX.format(OTS_SHARE, "f_779004528206"),
                      "https://sites.google.com/view/reside-dehaze-datasets/reside-%CE%B2"),
    "OTS_part3.zip": (BOX.format(OTS_SHARE, "f_779004033141"),
                      "https://sites.google.com/view/reside-dehaze-datasets/reside-%CE%B2"),
    "OTS_part4.zip": (BOX.format(OTS_SHARE, "f_779003792417"),
                      "https://sites.google.com/view/reside-dehaze-datasets/reside-%CE%B2"),
    # Rain100L / RainTrainL (JORDER), as linked by AirNet and PromptIR
    "Rain100L.zip": (GDRIVE.format("1-3Y7TLZ5EpYYZmFLkRKjV508kcBeibjU"),
                     "https://drive.google.com/drive/folders/1-_Tw-LHJF4vh8fpogKgZx1EQ9MhsJI_f"),
    "RainTrainL.zip": (GDRIVE.format("1tiCYr_-ptzwYlRaQOtsI-7seXkrNo-bs"),
                       "https://drive.google.com/drive/folders/1-_Tw-LHJF4vh8fpogKgZx1EQ9MhsJI_f"),
    # BSDS500 (BSD400 = train + test, CBSD68 = 68 images of val)
    "BSR_bsds500.tgz": ("https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz",
                        "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html"),
    # Waterloo Exploration Database
    "exploration_database_and_code.rar": (
        "https://ivc.uwaterloo.ca/database/WaterlooExploration/exploration_database_and_code.rar",
        "https://ivc.uwaterloo.ca/database/WaterlooExploration/"),
    # GoPro, the authors' Hugging Face mirror (CC BY 4.0)
    "GOPRO_Large.zip": ("https://huggingface.co/datasets/snah/GOPRO_Large/resolve/main/GOPRO_Large.zip",
                        "https://seungjunnah.github.io/Datasets/gopro"),
    # LOL
    "LOLdataset.zip": (GDRIVE.format("157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB"),
                       "https://daooshee.github.io/BMVC2018website/"),
}

CBSD68_IDS = """
101085 101087 102061 103070 105025 106024 108005 108070 108082 109053 119082 12084 123074 126007
130026 134035 14037 143090 145086 147091 148026 148089 157055 159008 160068 16077 163085 167062
167083 170057 175032 175043 182053 189080 19021 196073 197017 208001 210088 21077 216081 219090
220075 223061 227092 229036 236037 24077 241004 241048 253027 253055 260058 271035 285079 291000
295087 296007 296059 299086 300091 302008 304034 304074 306005 3096 33039 351093
""".split()


class Prep:
    def __init__(self, root, keep_downloads):
        self.root = root
        self.dl_dir = os.path.join(root, "_downloads")
        self.keep = keep_downloads
        os.makedirs(self.dl_dir, exist_ok=True)

    # ---------------------------------------------------------------- helpers
    def path(self, *parts):
        return os.path.join(self.root, *parts)

    def done(self, step):
        return os.path.exists(self.path(".done", step))

    def mark(self, step):
        os.makedirs(self.path(".done"), exist_ok=True)
        open(self.path(".done", step), "w").close()

    def fetch(self, name):
        """Download SOURCES[name] into _downloads/ (reusing a finished download) and return its path."""
        dst = os.path.join(self.dl_dir, name)
        if os.path.exists(dst):
            return dst
        url, page = SOURCES[name]
        tmp = dst + ".part"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                if "text/html" in r.headers.get("Content-Type", ""):
                    raise RuntimeError("got a web page instead of the file (quota or changed link)")
                total = int(r.headers.get("Content-Length", 0)) or None
                with tqdm(total=total, unit="B", unit_scale=True, desc=name) as bar:
                    for chunk in iter(lambda: r.read(1 << 20), b""):
                        f.write(chunk)
                        bar.update(len(chunk))
            os.replace(tmp, dst)
        except Exception as e:
            if os.path.exists(tmp):
                os.remove(tmp)
            sys.exit(
                "\nCould not download {} ({}).\n  URL:  {}\n  Page: {}\n"
                "Download it by hand, save it as {}, and run this script again.".format(name, e, url, page, dst)
            )
        return dst

    def release(self, *names):
        if self.keep:
            return
        for name in names:
            p = os.path.join(self.dl_dir, name)
            if os.path.exists(p):
                os.remove(p)

    @staticmethod
    def unzip(zip_path, rules):
        """Extract zip members. rules: list of (member prefix, out dir, rename fn(prefix-relative path) or None)."""
        n = 0
        with zipfile.ZipFile(zip_path) as z:
            for info in z.infolist():
                name = info.filename
                if info.is_dir() or "__MACOSX" in name or os.path.basename(name).startswith("."):
                    continue
                for prefix, out_dir, rename in rules:
                    if name.startswith(prefix):
                        rel = name[len(prefix):]
                        out = os.path.join(out_dir, rename(rel) if rename else os.path.basename(rel))
                        os.makedirs(os.path.dirname(out), exist_ok=True)
                        with z.open(info) as src, open(out, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        n += 1
                        break
        return n

    # ------------------------------------------------------------- test sets
    def sots(self):
        z = self.fetch("SOTS.zip")
        out = self.path("test", "SOTS_outdoor")
        n = self.unzip(z, [("SOTS/outdoor/hazy/", os.path.join(out, "IN"), None),
                           ("SOTS/outdoor/gt/", os.path.join(out, "GT"), None)])
        print("SOTS-Outdoor: %d files" % n)
        self.release("SOTS.zip")

    def rain100l(self):
        z = self.fetch("Rain100L.zip")
        tmp = self.path("_tmp_rain100l")
        self.unzip(z, [("Rain100L/rainy/", os.path.join(tmp, "input"), None),
                       ("Rain100L/norain-", os.path.join(tmp, "target"), lambda r: "norain-" + r)])
        # rain-001.png / norain-001.png -> 1.png, cropped from 481x321 to 480x320 as in our evaluation
        for sub in ("input", "target"):
            out_dir = self.path("test", "Rain100L", sub)
            os.makedirs(out_dir, exist_ok=True)
            for f in sorted(os.listdir(os.path.join(tmp, sub))):
                img = cv2.imread(os.path.join(tmp, sub, f), cv2.IMREAD_UNCHANGED)
                h, w = img.shape[:2]
                idx = int(os.path.splitext(f)[0].split("-")[-1])
                cv2.imwrite(os.path.join(out_dir, "%d.png" % idx), img[: h - h % 2, : w - w % 2])
        shutil.rmtree(tmp)
        print("Rain100L: %d pairs" % len(os.listdir(self.path("test", "Rain100L", "input"))))
        self.release("Rain100L.zip")

    def cbsd68(self):
        tgz = self.fetch("BSR_bsds500.tgz")
        clean = self.path("test", "denoising_testsets", "CBSD68")
        os.makedirs(clean, exist_ok=True)
        with tarfile.open(tgz) as t:
            for i in CBSD68_IDS:
                buf = t.extractfile("BSR/BSDS500/data/images/val/%s.jpg" % i).read()
                img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
                cv2.imwrite(os.path.join(clean, i + ".png"), img)
        # sigma = 25 noise, seed 0 (scripts/generate_LQ.py defaults)
        np.random.seed(0)
        generate_LQ(clean, self.path("test", "denoising_testsets", "CBSD68_25"), 25)
        print("CBSD68: %d images (+ sigma 25)" % len(CBSD68_IDS))
        # the archive is also used for BSD400; released by bsd400() or at the end of the test split

    def gopro(self, test=True, train=False):
        # test/<seq>/blur/000001.png   -> test/GoPro/input/<seq>-000001.png
        # train/<seq>/blur/000047.png  -> train/motion-blurry/LQ/<seq>_000047.png
        z = self.fetch("GOPRO_Large.zip")
        n = {"test": 0, "train": 0}
        with zipfile.ZipFile(z) as zf:
            for info in tqdm(zf.infolist(), desc="GoPro"):
                name = info.filename
                parts = name.split("/")
                if info.is_dir() or len(parts) != 4 or parts[2] not in ("blur", "sharp"):
                    continue  # skips blur_gamma
                split, seq, kind, frame = parts
                if split == "test" and test:
                    out = self.path("test", "GoPro", "input" if kind == "blur" else "target", "%s-%s" % (seq, frame))
                elif split == "train" and train:
                    out = self.path("train", "motion-blurry", "LQ" if kind == "blur" else "GT", "%s_%s" % (seq, frame))
                else:
                    continue
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with zf.open(info) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                n[split] += 1
        print("GoPro: %d test files, %d train files" % (n["test"], n["train"]))

    def lol(self, test=True, train=False):
        z = self.fetch("LOLdataset.zip")
        rules = []
        if test:
            rules += [("eval15/low/", self.path("test", "LOL", "low"), None),
                      ("eval15/high/", self.path("test", "LOL", "high"), None)]
        if train:
            rules += [("our485/low/", self.path("train", "low-light", "LQ"), None),
                      ("our485/high/", self.path("train", "low-light", "GT"), None)]
        print("LOL: %d files" % self.unzip(z, rules))

    # ------------------------------------------------------------ train sets
    def ots(self):
        lq, gt = self.path("train", "hazy", "LQ"), self.path("train", "hazy", "GT")
        for k in range(1, 5):
            name = "OTS_part%d.zip" % k
            print("OTS part %d: %d files" % (k, self.unzip(self.fetch(name), [("part%d/" % k, lq, None)])))
            self.release(name)
        print("OTS clear: %d files" % self.unzip(self.fetch("OTS_clear.zip"), [("clear/", gt, None)]))
        self.release("OTS_clear.zip")

    def raintrainl(self):
        z = self.fetch("RainTrainL.zip")
        out = self.path("train", "rainy", "RainTrainL")
        n = self.unzip(z, [("RainTrainL/rain-", os.path.join(out, "LQ"), lambda r: "rain-" + r),
                           ("RainTrainL/norain-", os.path.join(out, "GT"), lambda r: "norain-" + r)])
        print("RainTrainL: %d files" % n)
        self.release("RainTrainL.zip")

    def bsd400_wed(self):
        out = self.path("train", "noisy_25", "GT")
        os.makedirs(out, exist_ok=True)
        with tarfile.open(self.fetch("BSR_bsds500.tgz")) as t:
            for m in t.getmembers():
                in_split = "/images/train/" in m.name or "/images/test/" in m.name
                if m.isfile() and m.name.endswith(".jpg") and in_split:
                    with t.extractfile(m) as src, open(os.path.join(out, os.path.basename(m.name)), "wb") as dst:
                        shutil.copyfileobj(src, dst)
        rar = self.fetch("exploration_database_and_code.rar")
        tmp = self.path("_tmp_wed")
        os.makedirs(tmp, exist_ok=True)
        # not every 7z build has the RAR codec, so fall through to the next tool on failure
        tools = [("bsdtar", ["-xf", rar, "-C", tmp]), ("unrar", ["x", "-o+", rar, tmp + os.sep]),
                 ("7z", ["x", "-y", "-o" + tmp, rar]), ("7za", ["x", "-y", "-o" + tmp, rar])]
        for tool, args in tools:
            if shutil.which(tool) and subprocess.run([tool] + args, stdout=subprocess.DEVNULL).returncode == 0:
                break
        else:
            sys.exit("Could not extract {}. Install a RAR extractor, e.g. bsdtar: "
                     "`conda install -c conda-forge libarchive`.".format(rar))
        for f in glob.glob(os.path.join(tmp, "**", "pristine_images", "*.bmp"), recursive=True):
            shutil.move(f, os.path.join(out, os.path.basename(f)))
        shutil.rmtree(tmp)
        print("BSD400 + WED: %d images" % len(os.listdir(out)))
        self.release("BSR_bsds500.tgz", "exploration_database_and_code.rar")

    # -------------------------------------------------------------- val set
    def val(self):
        """Validation split used to monitor training: the five test sets in <task>/{LQ,GT} layout."""
        def put(src, dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy(src, dst)

        pairs = {
            "rainy_L": ("test/Rain100L/input", "test/Rain100L/target"),
            "noisy_25": ("test/denoising_testsets/CBSD68_25", "test/denoising_testsets/CBSD68"),
            "motion-blurry": ("test/GoPro/input", "test/GoPro/target"),
            "low-light": ("test/LOL/low", "test/LOL/high"),
        }
        for task, (lq, gt) in pairs.items():
            for f in sorted(os.listdir(self.path(lq))):
                put(self.path(lq, f), self.path("val", task, "LQ", f))
                put(self.path(gt, f), self.path("val", task, "GT", f))
        # SOTS: several hazy images share one clear image -> give each hazy image its own GT copy
        sots = self.path("test", "SOTS_outdoor")
        gts = {os.path.splitext(f)[0]: f for f in os.listdir(os.path.join(sots, "GT"))}
        for f in sorted(os.listdir(os.path.join(sots, "IN"))):
            put(os.path.join(sots, "IN", f), self.path("val", "hazy", "LQ", f))
            g = gts[f.split("_")[0]]
            put(os.path.join(sots, "GT", g), self.path("val", "hazy", "GT", os.path.splitext(f)[0] + os.path.splitext(g)[1]))
        print("val: built from the test sets")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="datasets", help="Output folder (default: ./datasets).")
    parser.add_argument("--split", choices=["test", "all"], default="test",
                        help="test: the five test sets. all: test + train + val.")
    parser.add_argument("--keep-downloads", action="store_true", help="Keep the downloaded archives.")
    args = parser.parse_args()

    p = Prep(args.root, args.keep_downloads)
    train = args.split == "all"
    steps = [
        ("SOTS", p.sots),
        ("Rain100L", p.rain100l),
        ("CBSD68", p.cbsd68),
        ("GoPro" + ("-all" if train else ""), lambda: p.gopro(test=True, train=train)),
        ("LOL" + ("-all" if train else ""), lambda: p.lol(test=True, train=train)),
    ]
    if train:
        steps += [("OTS", p.ots), ("RainTrainL", p.raintrainl), ("BSD400-WED", p.bsd400_wed), ("val", p.val)]
    for name, fn in steps:
        if p.done(name):
            print("%s: already prepared, skipping" % name)
            continue
        fn()
        p.mark(name)
    p.release("GOPRO_Large.zip", "LOLdataset.zip")
    if not train:
        p.release("BSR_bsds500.tgz")
    print("Done. Datasets are in %s" % os.path.abspath(args.root))


if __name__ == "__main__":
    main()
