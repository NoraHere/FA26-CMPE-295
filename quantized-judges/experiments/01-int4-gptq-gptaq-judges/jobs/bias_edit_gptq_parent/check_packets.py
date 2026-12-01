import hashlib,json,sys
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'code/operating-point060001'))
import runner
for arm in ('JUDGE_MIX','alpha005','alpha010','alpha020'):
 p=base/f'packets/{arm}.json';doc=json.loads(p.read_text());runner.validate_packet(doc)
 print(json.dumps({'arm':arm,'packet_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'pure_packet_file_identity_pass':True,'new_model_calls':0}))
