"""Download the pinned official English motion subset, excluding audio/video."""
import argparse
import json
import shutil
import os,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
from huggingface_hub import HfApi,hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

REPO='haiyangliu0/BEAT2'
REVISION='8689ecb43513ba31964fd60e0ca69be02d3b0872'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--inspect',action='store_true')
    a=p.parse_args()
    info=HfApi().dataset_info(REPO,revision=REVISION,files_metadata=True)
    files=[f for f in info.siblings if f.rfilename.startswith('beat_english_v2.0.0/smplxflame_30/')
           or f.rfilename in ('beat_english_v2.0.0/train_test_split.csv','README.md','.gitattributes')]
    size=sum(f.size or 0 for f in files)
    print(json.dumps(dict(repository=REPO,revision=REVISION,files=len(files),bytes=size),indent=2))
    if a.inspect:return
    existing=next((x for x in [a.output,*a.output.parents] if x.exists()),Path.cwd())
    remaining=sum(f.size or 0 for f in files if not (a.output/f.rfilename).exists())
    if shutil.disk_usage(existing).free < remaining+2*1024**3:
        raise RuntimeError('Insufficient free space: reserve the remaining download plus 2 GiB for processing')
    a.output.mkdir(parents=True,exist_ok=True)
    def download(f):
        for attempt in range(20):
            try:return hf_hub_download(REPO,f.rfilename,repo_type='dataset',revision=REVISION,local_dir=a.output)
            except HfHubHTTPError as error:
                if error.response.status_code not in (429,500,502,503,504):raise
                delay=min(60,5*(attempt+1));print(f'Download temporarily limited; retrying {f.rfilename} in {delay}s',flush=True);time.sleep(delay)
        raise RuntimeError(f'Download retries exhausted: {f.rfilename}')
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,_ in enumerate(pool.map(download,files),1):
            if i%50==0:print(f'Completed {i}/{len(files)} files',flush=True)
    (a.output/'download_manifest.json').write_text(json.dumps(dict(repository=REPO,revision=REVISION,
        files=[dict(path=f.rfilename,bytes=f.size,blob_id=f.blob_id) for f in files]),indent=2))

if __name__=='__main__':main()
