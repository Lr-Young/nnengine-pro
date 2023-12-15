import streamlit as st

import json
# Store the initial value of widgets in session state

# -- Set page config
pagetitle = 'nnengine-create'

st.set_page_config(page_title=pagetitle, page_icon=":eyeglasses:")

st.title("创建")

if "data" not in st.session_state:
    st.session_state.data  =[
         
    ]

name_dict = {
    "Linear":{
        "type":"类型",
        "n_inputs":"输入维度",
        "n_outputs":"输出维度",
        
    },
    "Conv2d":{
        "type":"类型",
        "n_inputs":"输入维度",
        "n_outputs":"输出维度",
        "filter_size":"卷积核大小",
        "stride":"步长",
        "padding":"填充",
        "bias":"是否加上偏置矩阵"
    },
    "MaxPool2d":{
        "type":"类型",
        "filter_size":"池化核大小",
        "stride":"步长",
        "padding":"填充",
        
    },
    "AvgPool2d":{
        "type":"类型",
        "filter_size":"池化核大小",
        "stride":"步长",
        "padding":"填充",
        
    },
    "LSTM":{
        "type":"类型",
        "n_inputs":"输入维度",
        "n_outputs":"输出维度",
        
    },
    "Tanh":{
        "type":"类型"
    },
    "Sigmoid":{
        "type":"类型"
    },
    "Relu":{
        "type":"类型"
    },
    "BatchNorm1d":{
        "type":"类型",
        "n_inputs":"输入维度"
    },
    "BatchNorm2d":{
        "type":"类型",
        "n_inputs":"输入维度"
    },
    "Dropout":{
        "type":"类型",
        "p":"丢弃率"
    },
    "Dropout2d":{
        "type":"类型",
        "p":"丢弃率"
    },
    "MNIST":{
        "type":"类型",
    },
    "SelfAttention":{
        "type":"类型",
        "n_inputs":"输入维度",
        "n_outputs":"输出维度",
        "mask":"是否使用mask"
    },
    "MultiAttention":{
        "type":"类型",
        "n_inputs":"输入维度",
        "n_outputs":"输出维度",
        "mask":"是否使用mask"
    },
    "AddNorm":{
        "type":"类型",
        "sentence_len":"句子长度",
        "n_inputs":"输入维度"
    },
    "FeedForward":{
        "type":"类型",
        "n_inputs":"输入维度",
        "ndrop_prob":"丢弃率"
    },
    "PositionEmbedding":{
        "type":"类型",
        "embedding_len":"嵌入长度",
        "sentence_len":"句子长度"
    },
    "EncoderBlock":{
        "type":"类型",
        "n_inputs":"输入维度",
        "sentence_len":"句子长度",
        "n_heads":"多头自注意力头数",
        "batch":"批处理大小",
        "hidden_feedforward":"feedforward中间隐藏层的个数",
        "ndrop_prob":"丢弃率"
    },
    "Encoder":{
        "type":"类型",
        "n_inputs":"输入维度",
        "sentence_len":"句子长度",
        "n_heads":"多头自注意力头数",
        "batch":"批处理大小",
        "hidden_feedforward":"feedforward中间隐藏层的个数",
        "ndrop_prob":"丢弃率",
        "block_num":"block的个数"
    },
    "DecoderBlock":{
        "type":"类型",
        "n_inputs":"输入维度",
        "sentence_len":"句子长度",
        "n_heads":"多头自注意力头数",
        "batch":"批处理大小",
        "hidden_feedforward":"feedforward中间隐藏层的个数",
        "ndrop_prob":"丢弃率"
    },
    "Decoder":{
        "type":"类型",
        "n_inputs":"输入维度",
        "sentence_len":"句子长度",
        "n_heads":"多头自注意力头数",
        "batch":"批处理大小",
        "hidden_feedforward":"feedforward中间隐藏层的个数",
        "ndrop_prob":"丢弃率",
        "block_num":"block的个数"
    },
    "Transformer":{
        "type":"类型",
        "encoder_block":"encoder块的个数",
        "decoder_block":"decoder块的个数",
        "batch":"批处理大小",
        
        "sentence_len":"句子长度",
        "n_inputs":"输入维度",
        "n_heads":"多头自注意力头数",
        
        "hidden_feedforward":"feedforward中间隐藏层的个数",
        "vocab_len":"单词表的大小"
    },
    
    
}
    
init_val = {
    "Conv2d":{
        "stride":1,
        "padding":0,
        "bias":1
    },
    "MaxPool2d":{
        "stride":0,
        "padding":0,
    },
    "AvgPool2d":{
        "stride":0,
        "padding":0,
    },
    "Dropout":{
        "p":"0.5"
    },
    "Dropout2d":{
        "p":"0.5"
    },
    "SelfAttention":{
        "mask":0
    },
    "MultiAttention":{
        "mask":0
    },
    "FeedForward":{
        "ndrop_prob":"1"
    },
    "Transformer":{
        "encoder_block":"3",
        "decoder_block":"5",
        "batch":"8",
        
        "sentence_len":"5",
        "n_inputs":"512",
        "n_heads":"2",
        
        "hidden_feedforward":"2048",
        "vocab_len":"1000"
    }
}

is_bool = {
    "Conv2d":["bias"],
    "SelfAttention":["mask"],
    "MultiAttention":["mask"],
}


    


def plus_one():
    flag = 0
    for key in st.session_state.tmp:
        if st.session_state.tmp[key] == None:
            flag = 1
    if flag:
        st.warning('请配置所有必要参数', icon="⚠️")
    else:
        st.session_state.data.append(st.session_state.tmp.copy())
        st.session_state.tmp = {}
    return

def save():
    with open("./config.json", "w") as file:
        json.dump(st.session_state.data, file, ensure_ascii=False,indent='\t')

def _delete(i):
    st.session_state.data.pop(i)

def set_param(key, value):
    st.session_state.tmp[key] = value

names = []
for key in name_dict:
    names.append(key)
    
type = st.selectbox(
    '选择要添加的类型',
    names)
if type:
    _tmp = {}
    for key in name_dict[type]:
        if type in init_val and key in init_val[type]:
            _tmp[key] = init_val[type][key]
        elif key == "type":
            _tmp[key] = type
        else:
            _tmp[key] = 0
    st.session_state.tmp = _tmp.copy()

if type:
    with st.form("Linear",border=False):
        for _key in name_dict[type]:
            if _key == "type":
                continue
            if type in init_val and _key in init_val[type]:
                _value = init_val[type][_key]
            else :
                _value = None
            if type in is_bool and _key in is_bool[type]:
                st.session_state.tmp[_key] = st.checkbox(
                    name_dict[type][_key],
                    key=_key,
                    value=_value 
                )
            else:
                st.session_state.tmp[_key] = st.text_input(
                        name_dict[type][_key],
                        key=_key,
                        value=_value 
                    )
        submitted = st.form_submit_button("确认")
        if submitted:
            plus_one()




named_data = []  
for item in st.session_state.data:
    tmp = {}
    for key in item:
        if key in name_dict[item["type"]]:
            tmp[name_dict[item["type"]][key]] = item[key]
        else:
            tmp[key] = item[key]
    named_data.append(tmp)



for i in range(len(st.session_state.data)):
    with st.container(border=True):
        st.dataframe(data=named_data[i],use_container_width=True)
        st.button("删除",on_click=_delete,args=[i],key="delete"+str(i))
       
#st.json(st.session_state.data)
st.button("完成", type="primary",on_click=save)
