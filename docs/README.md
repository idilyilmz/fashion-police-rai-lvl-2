# Fashion police Readme

## How to download uv
1. make sure python and pip are installed
2. pip install uv
3. move to main folder (cd [project])
4. check installment of uv (uv --version)

## how to setup new venv
only use this when making a completely new venv, if a venv is already made, see below
1. create venv (uv init)
2. add dependencies (uv add [torch])

if necessary, add venv to gitignore

## how to setup existing venv
1. uv sync

## start venv windows
1. .venv/Scripts/Activate.ps1

## start venv linux
1. source .venv/bin/activate


## Dataset

The dataset is not stored in the repository due to its size.

Download the dataset here:
https://www.kaggle.com/datasets/ashwingupta3012/male-and-female-faces-dataset

Place the dataset in:

data/gender_dataset/