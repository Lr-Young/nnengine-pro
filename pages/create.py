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

if "row" not in st.session_state:
    st.session_state.row = 0
#if "tmp" not in st.session_state:
    


def plus_one():
    
    st.session_state.row += 1
    st.session_state.data.append(st.session_state.tmp.copy())
    
    return

def save():
    with open("./config.json", "w") as file:
        json.dump(st.session_state.data, file, ensure_ascii=False)


if "visibility" not in st.session_state:
    st.session_state.visibility = "visible"
    st.session_state.disabled = False


type = st.selectbox(
    '选择要添加的类型',
    ('全连接层', '卷积层'))
if type:
    if(type=="全连接层"):
        st.session_state.tmp = {"类型": "全连接层", "参数1": 4, "参数2": True}
    if(type=="卷积层"):
        st.session_state.tmp = {"类型": "卷积层", "参数1": 4, "参数2": True, "参数3":10}
col1, col2 = st.columns(2)
if(type == '全连接层'):
    with st.form("全连接层"):
        st.write("全连接层")
        
        with col1:
            
            param1 = st.text_input(
                
                "参数1",
                key="参数1",
            )
            param2 = st.text_input(
             
                "参数2",
                key="参数2",
            )
            if param1:
                st.session_state.tmp["参数1"] = param1
            if param2:
                st.session_state.tmp["参数2"] = param2
        
            
            
            # Every form must have a submit button.
        submitted = st.form_submit_button("确认")
        if submitted:
            plus_one()
     
if(type == '卷积层'):
    with st.form("卷积层"):
        st.write("卷积层")
        
        with col1:
            
            param1 = st.text_input(
                
                "参数1",
                key="参数1",
            )
            param2 = st.text_input(
             
                "参数2",
                key="参数2",
            )
            if param1:
                st.session_state.tmp["参数1"] = param1
            if param2:
                st.session_state.tmp["参数2"] = param2
        with col2:
            param3 = st.text_input(
                "参数3",
                key="参数3",
            )
            if param3:
                st.session_state.tmp["参数3"] = param3
            
            
            # Every form must have a submit button.
        submitted = st.form_submit_button("确认")
        if submitted:
            plus_one()
           

st.dataframe(data=st.session_state.data)
st.json(st.session_state.data)
st.button("完成", type="primary",on_click=save)
