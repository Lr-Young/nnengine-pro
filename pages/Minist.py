import numpy as np
import tqdm
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
from config import Config
from lightGE.core import Tensor, MNIST
from lightGE.data import DataLoader
from lightGE.data.mnist import MnistDataset
from lightGE.utils import SGD, Trainer, nll_loss

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5MB
check_eval = False
uploaded_file = None

# -- Set page config
pagetitle = 'nnengine-Mnist'

st.set_page_config(page_title=pagetitle, page_icon=":eyeglasses:")

def evaluate(model, dataset):
    model.eval()
    dataloader = DataLoader(dataset, batch_size=128, shuffle=False)
    correct = 0
    bar = tqdm.tqdm(dataloader)
    i = 0
    for x, y in bar:
        y_pred = model(Tensor(x))
        y_pred = np.argmax(y_pred.data, axis=1)
        y = np.argmax(y.data, axis=1)
        correct += np.sum(y_pred == y)
        i += 128
        bar.set_description("acc: {}".format(correct / i))
    return correct / len(dataset)


with st.sidebar:
    tab_train, tab_eval = st.tabs(["模型训练", "模型预测"])
    with tab_train:
        dataDir = st.text_input('**数据路径：**', value="./res/mnist/", placeholder="Type dataset path...")
        epochs = st.number_input("**选择epochs大小:**", value=10, placeholder="Type a number...")
        batch = st.number_input("**选择batch大小:**", value=10, placeholder="Type a number...")
        optimizer = st.selectbox('**选择优化器:**', ('SGD', 'Adam', 'AdaGrad', 'RMSprop', 'SGDMomentum'))
        loss_func = st.selectbox('**选择损失函数:**', ('nll_loss', 'mseLoss', 'maeLoss', 'crossEntropyLoss', 'huberLoss'),
                                 help='这里是一些建议')
        save_model = st.checkbox('*Save the model*')
        check_train = st.button(':sparkles: :rainbow[Start Train]')

    with tab_eval:
        st.header("模型预测")
        uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

        check_eval = st.button(':sparkles: :rainbow[开始预测]')

st.title("Minist")

if check_train:
    start = True
    config = Config(dataset='MnistDataset', dataDir=dataDir, model='MNIST', epochs=epochs, optimizer=optimizer,
                    loss=loss_func, batch=batch)
    mnist_dataset = config.dataset
    m = config.model
    trainer = config.trainer

    train_dataset, eval_dataset = mnist_dataset.split(0.7)
    trainer.train(DataLoader(train_dataset, trainer.batch_size), DataLoader(eval_dataset, trainer.batch_size))
    end = True
    evaluate(trainer.m, eval_dataset)

if check_eval:
    cache_path = 'tmp/mnist.pkl'
    trainer = Trainer(load_path=cache_path)
    mnist_dataset = MnistDataset()
    mnist_dataset.load_data('./res/mnist/')
    train_dataset, eval_dataset = mnist_dataset.split(0.9)
    if uploaded_file is not None:
        if uploaded_file.size > MAX_FILE_SIZE:
            st.error("上传的文件太大，请上传小于 5MB 的图片。")
        else:
            # 读取图片并转换为模型可以处理的格式
            image = Image.open(uploaded_file).convert('L')  # 转换为灰度图像
            image = image.resize((28, 28))  # 调整大小
            img_array = np.array(image) / 255.0  # 归一化

            # 显示上传的图片
            st.image(image, caption="上传的图片", use_column_width=True)

            # 将图片转换为模型需要的格式
            img_tensor = Tensor(img_array.reshape(1, 1, 28, 28))  # 添加额外的批处理和通道维度

            # 进行预测
            y_pred = trainer.m(img_tensor)
            y_pred = np.argmax(y_pred.data, axis=1)[0]

            # 显示预测结果
            st.markdown('**预测数字: {}**'.format(y_pred))

    # # 显示前3个图像和它们的预测
    # for i in range(3):
    #     x, y = eval_dataset[i]
    #     # 确保输入是四维的
    #     if len(x.shape) == 3:
    #         x = np.expand_dims(x, axis=0)
    #     y_pred = trainer.m(Tensor(x))
    #     y_pred = np.argmax(y_pred.data, axis=1)[0]
    #
    #     # 使用 Streamlit 的 st.image 显示图像和预测
    #     st.image(x.reshape(28, 28),use_column_width=True)
    #     st.markdown('**Predicted: {}**'.format(y_pred))
