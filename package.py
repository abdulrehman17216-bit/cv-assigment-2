from pathlib import Path
import zipfile, json, re
out=Path('outputs')
must=['experiment.py','requirements.txt','README.txt','demo_stream.sh','make_report.py','package.py','data/manifest.json','outputs/metrics.json','outputs/train/results.csv','outputs/train/args.yaml','outputs/train/weights/best.pt','outputs/train/results.png','outputs/comparison.png','outputs/sample-ids.json','outputs/AI375-YOLOv8-Technical-Report.pdf']
must.extend(f'outputs/sample-{i}.jpg' for i in range(1,6))
optional=['outputs/prepare.log','outputs/training.log','outputs/evaluation.log','outputs/demo-run.log','outputs/demo-output.log','outputs/baseline-predictions.json','outputs/fine_tuned-predictions.json','outputs/YOLOv8n-Live-Stream-Demo.mp4']
zpath=out/'AI375-YOLOv8-Submission-Package.zip'
with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for f in must+[p for p in optional if Path(p).is_file()]:
        p=Path(f)
        assert p.is_file() and p.stat().st_size>0, p
        inner='best.pt' if f.endswith('/weights/best.pt') else f
        if p.suffix in ('.yaml','.log'):
            data=p.read_text(errors='replace')
            data=data.replace(str(Path.cwd()),'.')
            data=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',data)
            z.writestr(inner,data)
        else:z.write(p,inner)
with zipfile.ZipFile(zpath) as z:
    assert z.testzip() is None
    print('Verified ZIP:',len(z.namelist()),'files')
