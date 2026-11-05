"""Run the full physical checks plus folded-start/reach/return checks."""
import sys
from evaluate_wf import main

if __name__=='__main__':
    # Also accept signed yaw from an already-running orchestration process.
    if '--yaw' in sys.argv:
        index=sys.argv.index('--yaw')+1
        if float(sys.argv[index])<0:
            sys.argv[index]=str(abs(float(sys.argv[index])))
            if '--mirror-yaw' not in sys.argv:sys.argv.append('--mirror-yaw')
    sys.argv+=['--folded-workspace']
    if '--duration' not in sys.argv:
        from pathlib import Path
        from wf_workspace import ConfigLoader
        import yaml
        checkpoint=Path(sys.argv[sys.argv.index('--checkpoint')+1])
        cfg=yaml.load((checkpoint.parent/'params/env.yaml').read_text(),Loader=ConfigLoader)
        duration=4*float(cfg['commands']['ee_pose'].get('path_duration_s',5.))
        sys.argv+=['--duration',str(duration)]
    raise SystemExit(main())
