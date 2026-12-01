import hashlib,json,sys
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'code/conventional-check055001'))
import runner
for arm in ('bf16','WIKI_REPLAY','JUDGE_MIX'):
 p=base/f'packets/{arm}.json';doc=json.loads(p.read_text());runner.validate_packet(doc)
 print(json.dumps({'arm':arm,'packet_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'pure_packet_file_identity_pass':True,'new_model_calls':0}))
