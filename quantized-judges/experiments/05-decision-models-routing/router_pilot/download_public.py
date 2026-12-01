import urllib.request, pathlib, hashlib, json, time
root=pathlib.Path('$HOME/router-pilot-001/model')
rev='326b01d81f61fff7fd4ae570e54b87a49119e490'
for name in ['model-00001-of-00001.safetensors','tokenizer.json','broad_head.safetensors']:
    dest=root/name
    print('download',name,flush=True)
    start=time.time()
    with urllib.request.urlopen(f'https://huggingface.co/vllm-sr/Vela-2.0-0.8B/resolve/{rev}/{name}',timeout=180) as r, dest.open('wb') as f:
        while chunk:=r.read(8*1024*1024): f.write(chunk)
    print(json.dumps({'file':name,'bytes':dest.stat().st_size,'sha256':hashlib.file_digest(dest.open('rb'),'sha256').hexdigest(),'seconds':time.time()-start}),flush=True)
