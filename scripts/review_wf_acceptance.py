"""Re-score immutable measurements transparently under an explicit rubric."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from wf_acceptance import PROFILES,apply_acceptance_profile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--profile',choices=PROFILES,default='practical_v1')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);index=[]
    for number,path in enumerate(args.input):
        original=json.loads(path.read_text());checkpoint=Path(original['checkpoint'])
        fp=original.get('evaluation_fingerprint',{})
        sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
        if fp.get('checkpoint_sha256')!=sha(checkpoint) or any(
                fp.get('configuration_sha256',{}).get(name)!=sha(checkpoint.parent/'params'/name)
                for name in ['env.yaml','agent.yaml']):
            raise ValueError('Source evidence must identify its exact unchanged checkpoint and configuration')
        result=apply_acceptance_profile(copy.deepcopy(original),args.profile)
        result.update(source_report=str(path.resolve()),source_report_sha256=sha(path),raw_measurements_changed=False)
        output=args.output/f'{number:02d}_{path.name}';output.write_text(json.dumps(result,indent=2)+'\n')
        index.append(dict(source=str(path.resolve()),report=str(output.resolve()),
            strict_passed=bool(original['passed']),profile_passed=result['passed'],
            diagnostic_only=bool(result.get('diagnostic_only',False)),
            failed_gates=[k for k,v in result['gates'].items() if not v]))
    (args.output/'index.json').write_text(json.dumps(dict(profile=args.profile,
        automatic_deployment=False,whole_robot_approved=False,reports=index),indent=2)+'\n')
    print(json.dumps(index,indent=2))


if __name__=='__main__':main()
