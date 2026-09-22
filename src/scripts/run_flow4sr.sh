cd ..
python main.py \
--train_name Flow4SR_LastFM \
--model_name Flow4SR \
--data_name lastfm \
--num_hidden_layers 4 \
--num_attention_heads 4 \
--adaln_blocks 4 \
--flow_dropout_prob 0.3 \
--lambda_ce 0.8 \
--euler_steps 5 \
--batch_size 512 \
--lr 0.0015 \
--weight_decay 0.0001
