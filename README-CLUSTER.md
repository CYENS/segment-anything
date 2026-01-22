# Cluster Workflow

## 1) SSH into the cluster

```bash
ssh cyenscluster
```

## 2) Go to the repo

```bash
cd /lustreFS/data/veupnea/cchadjiminas/projects/segment-anything
```

## 3) Get a GPU node

Use whatever your cluster provides. Common options:

```bash
# Slurm example
srun --pty --gres=gpu:1 --time=02:00:00 bash
```

## 4) Activate the env

```bash
micromamba activate segment-anything
```

## 5) Register the kernel (one-time)

```bash
python -m ipykernel install --user --name segment-anything --display-name "segment-anything"
```

## 6) Start Jupyter (on the GPU node)

```bash
jupyter notebook --no-browser --port 8888
```

## 7) Forward the port from your local PC

Add or use this SSH config on your local machine:

```sshconfig
Host cyenscluster
  HostName 82.116.197.12
  User cchadjiminas
  IdentityFile ~/.ssh/id_cyenscluster

Host cyensclustergpu1
  HostName gpu01.cluster
  User cchadjiminas
  ProxyJump cyenscluster
  LocalForward 58888 127.0.0.1:8888
```

Then connect:

```bash
ssh cyensclustergpu1
```

Open this on your local PC:

```
http://localhost:58888
```

## Build Steps (one-time)

```bash
micromamba create -n segment-anything -c conda-forge python=3.10.19
micromamba activate segment-anything
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -e /lustreFS/data/veupnea/cchadjiminas/projects/segment-anything
pip install jupyter
```
