# Is CSI confounded by token frequency? (work in progress)

**Question.** Do the low-CSI 'context-free' neurons mostly fire on high-frequency tokens, and does controlling for token frequency change the early/late layer gap?

**Status.** Script ran but did not finish cleanly: exit 1 (5.1s).

**What was tried.** Load results/csi_matrix.npy. For each neuron, use neuron_spotlight-style top-k max activating tokens over a 2k-sample WikiText-103 slice to get its 'preferred token.' Compute unigram frequency of that token from the same WikiText slice. Measure Spearman correlation between log-frequency and CSI, per layer and overall. Then rerun the early-vs-late Mann-Whitney test on a frequency-stratified subsample (match early and late neurons by preferred-token frequency bucket) and compare effect sizes to the unstratified baseline from stats.py.

**Next.** Debug the script, then re-run. Most likely the dataset / dependency setup needs adjustment.

```
ERROR: ValueError: This file contains pickled (object) data. If you trust the file you can load it unsafely using the `allow_pickle=` keyword argument or `pickle.load()`.
Traceback (most recent call last):
  File "/tmp/portfolio-agent/mlp-neuron-context-sensitivity/experiments/csi-token-frequency-confound/run_experiment.py", line 368, in <module>
    main()
  File "/tmp/portfolio-agent/mlp-neuron-context-sensitivity/experiments/csi-token-frequency-confound/run_experiment.py", line 172, in main
    csi = load_csi()
          ^^^^^^^^^^
  File "/tmp/portfolio-agent/mlp-neuron-context-sensitivity/experiments/csi-token-frequency-confound/run_experiment.py", line 69, in load_csi
    csi = np.load(CSI_PATH)
          ^^^^^^^^^^^^^^^^^
  File "/tmp/portfolio-agent/mlp-neuron-context-sensitivity/.venv-experiment/lib/python3.12/site-packages/numpy/lib/_npyio_impl.py", line 489, in load
    raise ValueError(
ValueError: This file contains pickled (object) data. If you trust the file you can load it unsafely using the `allow_pickle=` keyword argument or `pickle.load()`.
```
