import io
import os
import shutil

import streamlit as st
import pickle
import zipfile

from lightGE.core.nn import Model

if 'classification_training_set_dir' not in st.session_state:
    st.session_state.classification_training_set_dir = ''

if 'classification_test_set_dir' not in st.session_state:
    st.session_state.classification_test_set_dir = ''

if 'classification_model_path' not in st.session_state:
    st.session_state.classification_model_path = ''

if 'hyper_param_dict' not in st.session_state:
    st.session_state.hyper_param_dict = dict()

if 'model_repr' not in st.session_state:
    st.session_state.model_repr = ''

if 'classification_training_set_uploaded' not in st.session_state:
    st.session_state.classification_training_set_uploaded = False

if 'classification_test_set_uploaded' not in st.session_state:
    st.session_state.classification_test_set_uploaded = False


def training_set_uploaded():
    st.session_state.classification_training_set_uploaded = True


def test_set_uploaded():
    st.session_state.classification_test_set_uploaded = True


with st.sidebar:
    st.subheader('当前超参数配置', divider='blue')
    with st.container(border=True):
        st.json(st.session_state.hyper_param_dict)
    st.subheader('当前模型', divider='blue')
    st.code(st.session_state.model_repr)


st.header('图像数据集选择', divider='blue')
with st.container(border=True):
    st.write('> 请保证选择的数据集为一个文件夹，该文件夹具有如下的结构')

    dir_example = dict()
    dir_example['training_set_directory'] = dict()
    dir_example['training_set_directory']['type1_directory'] = ['type1_image1.png', 'type1_image2.png', 'type1_image3.png', '...']
    dir_example['training_set_directory']['type2_directory'] = ['type2_image1.png', 'type2_image2.png', 'type2_image3.png', '...']
    dir_example['training_set_directory']['type3_directory'] = ['type3_image1.png', 'type3_image2.png', 'type3_image3.png', '...']

    st.json(dir_example)

    uploaded_training_file = st.file_uploader('选择训练集zip文件', type='.zip', on_change=training_set_uploaded)
    if st.session_state.classification_training_set_uploaded and uploaded_training_file is not None:
        with st.status('zip文件处理中...'):
            st.write('读取zip文件中...')
            zip_file = zipfile.ZipFile(uploaded_training_file)
            st.write('读取zip文件完成✅')
            st.write('解压zip文件...')
            new_dir = 'res/zip_unpack/training_set'
            dir_name = zip_file.namelist()[0]
            if os.path.exists(new_dir):
                shutil.rmtree(new_dir)
            os.makedirs(new_dir)
            zip_file.extractall(new_dir)
            st.write('解压zip文件完成✅')
            st.session_state.classification_training_set_dir = os.path.join(new_dir, dir_name)
        st.session_state.classification_training_set_uploaded = False

    uploaded_test_file = st.file_uploader('选择测试集zip文件', type='.zip', on_change=test_set_uploaded)
    if st.session_state.classification_test_set_uploaded and uploaded_test_file is not None:
        with st.status('zip文件处理中...'):
            st.write('读取zip文件...')
            zip_file = zipfile.ZipFile(uploaded_test_file)
            st.write('读取zip文件完成✅')
            st.write('解压zip文件...')
            new_dir = 'res/zip_unpack/test_set'
            dir_name = zip_file.namelist()[0]
            if os.path.exists(new_dir):
                shutil.rmtree(new_dir)
            os.makedirs(new_dir)
            zip_file.extractall(new_dir)
            st.write('解压zip文件完成✅')
            st.session_state.classification_test_set_dir = os.path.join(new_dir, dir_name)
        st.session_state.classification_test_set_uploaded = False

    if st.session_state.classification_training_set_dir != '' \
        and st.session_state.classification_test_set_dir != '':
        st.session_state.controller.config_path([st.session_state.classification_training_set_dir,
                                                 st.session_state.classification_test_set_dir])

train = st.button('开始训练！', type='primary')
if train:
    st.session_state.controller.config_task('Image Classification')
    with st.status('训练前准备...'):
        st.write('准备训练器')
        st.session_state.controller.prepare_trainer()
        st.write('准备训练器完成✅')
    st.session_state.controller.train()

