cd ..
python main.py \
--train_name SASRec_LastFM \
--model_name SASRec \
--data_name lastfm \
--batch_size 512 \
--lr 0.001 \
--weight_decay 0.0001
