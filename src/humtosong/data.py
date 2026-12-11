"""Download the MLEnd Hums and Whistles II sample (800 recordings) from GitHub."""
import os, glob, zipfile, urllib.request

URLS = [
    "https://media.githubusercontent.com/media/thekmannn/MLEndHW_Sample/main/MLEndHWII_Sample_800.zip",
    "https://github.com/thekmannn/MLEndHW_Sample/raw/main/MLEndHWII_Sample_800.zip",
]


def get_dataset(data_dir=os.path.join("Data", "MLEndHW")):
    """Return the folder with the 800 .wav files, downloading and unzipping them first if needed."""
    audio_dir = os.path.join(data_dir, "MLEndHWII_sample_800")
    if len(glob.glob(os.path.join(audio_dir, "*.wav"))) == 800:
        return audio_dir
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, "MLEndHWII_Sample_800.zip")
    if not os.path.exists(zip_path):
        print("Downloading the dataset from GitHub (about 1.5 GB)...")
        for i, url in enumerate(URLS):
            try:
                urllib.request.urlretrieve(url, zip_path + ".part")
                break
            except Exception:
                if i == len(URLS) - 1:
                    raise
        os.replace(zip_path + ".part", zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data_dir)
    return audio_dir
