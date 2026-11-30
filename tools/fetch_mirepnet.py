"""Download pinned public MIRepNet weights and preserve official provenance."""

import subprocess

from huggingface_hub import hf_hub_download

from foundation_mirepnet import OUT, HUB_REVISION, verify_pretrained
from strong_joint_common import write_json


def main():
    source = OUT / "upstream"
    if not source.exists():
        subprocess.run(["git", "clone", "https://github.com/staraink/MIRepNet.git", str(source)], check=True)
    expected = "b35d113cd7b1629b1e0f35a5f2495ee15c69c291"
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != expected:
        subprocess.run(["git", "-C", str(source), "checkout", "--detach", expected], check=True)
    for repo, revision, files, subfolder in [
        ("braindecode/mirepnet-pretrained", HUB_REVISION,
         ["config.json", "model.safetensors", "mirepnet_channels.json", "README.md", "LICENSE", "convert_mirepnet_checkpoint.py"], "pretrained"),
        ("starself/MIRepNet", "9bac0439c0d3e9ffdb40ca675d61a51b439a446e", ["MIRepNet.pth"], "official_weights")]:
        for filename in files:
            path = hf_hub_download(repo_id=repo, filename=filename, revision=revision, local_dir=OUT / subfolder)
            print("Available", path, flush=True)
    provenance = verify_pretrained()
    write_json(OUT / "pretrained_provenance.json", provenance)
    print("Official and converted retained tensors match exactly")


if __name__ == "__main__":
    main()
