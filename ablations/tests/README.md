# Tests of the ablation package

They run on synthetic patients, on CPU, in under half a minute, with the environment of `../requirements.txt`:

```bash
python -m pytest ablations/tests -c /dev/null --rootdir ablations --confcutdir ablations
```
