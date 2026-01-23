# MultiFPT

The source code for our paper "MultiFPT: Towards Multi-Attribute Fairness in Pre-Trained Graph Neural Networks via Prompt Tuning" accepted by WWW'26. 
To install requirements:

`pip install -r requirements.txt`

To run experiments on NBA: 
`python main.py --dataset nba --model MultiFPT --add_ratio 0.5 --remove_ratio 0.5 --lambda_1 1  --lambda_fair 50 --hsic_compute gaussian_union --pretrained_gnn gcn`

# Acknowledgement
Our code is developed based on [PyGDebias](https://github.com/yushundong/PyGDebias) library.
