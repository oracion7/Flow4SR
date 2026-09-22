from model.bert4rec import BERT4RecModel
from model.caser import CaserModel
from model.flow4sr import Flow4SRModel
from model.fmlprec import FMLPRecModel
from model.gru4rec import GRU4RecModel
from model.sasrec import SASRecModel

MODEL_DICT = {
    "caser": CaserModel,
    "gru4rec": GRU4RecModel,
    "sasrec": SASRecModel,
    "bert4rec": BERT4RecModel,
    "fmlprec": FMLPRecModel,
    "flow4sr": Flow4SRModel,
}
