from modelscope.msdatasets import MsDataset
from modelscope.utils.constant import DownloadMode

ms_train_dataset = MsDataset.load(
            'cats_and_dogs', namespace='tany0699',
            subset_name='default', split='train') # 加载训练集
print(next(iter(ms_train_dataset)))

ms_val_dataset = MsDataset.load(
            'cats_and_dogs', namespace='tany0699',
            subset_name='default', split='validation') # 加载验证集
print(next(iter(ms_val_dataset)))