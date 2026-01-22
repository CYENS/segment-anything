We built an Apptainer image `/trinity/home/cchadjiminas/data/cchadjiminas/containers/segment-anything-ui.sif` from `/lustreFS/data/veupnea/cchadjiminas/projects/segment-anything/segment-anything-ui.def`, with YARN/XDG/TMP vars in `%environment`. Launcher script `/lustreFS/data/veupnea/cchadjiminas/projects/segment-anything/launch-interactive-container.sh` runs:

```
apptainer run --cleanenv --home /tmp/home --bind "$SAM_REPO:/workspace" "$SAM_CONTAINER"
```

For the npm demo: added `ajv`/`ajv-keywords` to `demo/package.json`; run `npm install --legacy-peer-deps`.

Web demo works on node `gpu01.cluster`; SSH config uses `ProxyJump`. WebSocket issue fixed by forwarding local `8080` to node `8080`.

Micromamba env for notebooks (GPU):

```
micromamba create -n segment-anything -c conda-forge -c pytorch -c nvidia \
  python=3.10 pytorch torchvision pytorch-cuda=12.1 \
  notebook ipykernel matplotlib opencv pycocotools
```
