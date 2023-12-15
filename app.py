import time

import streamlit as st

# -- Set page config
apptitle = 'nnengine-pro'

st.set_page_config(page_title=apptitle, page_icon=":eyeglasses:")

# Title the app
st.title(':bulb: 神经网络引擎框架')

st.subheader(':green[Finished]')
st.markdown("""
 * :blue[Test.py]的搭建(左侧bar)
""")
st.subheader(':red[Todo]')
st.markdown("""
 * 配置模型其他部分(数据集、损失函数)
 * Your plots will appear below
""")
with st.sidebar:
    st.header("Configuration")
    api_options = ("echarts", "pyecharts")
    selected_api = st.selectbox(
        label="Choose your preferred API:",
        options=api_options,
    )
    # -- Select for high sample rate data
    fs = 4096
    maxband = 1200
    high_fs = st.sidebar.checkbox('Full sample rate data')
    if high_fs:
        fs = 16384
        maxband = 2000

    # -- Create sidebar for plot controls
    st.sidebar.markdown('## Set Plot Parameters')
    dtboth = st.sidebar.slider('Time Range (seconds)', 0.1, 8.0, 1.0)  # min, max, default
    dt = dtboth / 2.0
    number = st.number_input("选择生成数据个数", value=100, placeholder="Type a number...")
    st.write('The current number is ', number)

if __name__ == '__main__':
    # st.button("Reset", type="primary")
    check = st.button('Say hello')
    if check:
        st.write('Why hello there')
    else:
        st.write('Goodbye')
    with open('./tmp/model.pkl', 'rb') as file:
        download = st.download_button(
            label="Download model as PKL",
            data=file,
            file_name='model.pkl',
        )
    if download:
        st.balloons()
    # Todo 配置模型其他部分(数据集、损失函数)
    with st.expander("Todo"):
        st.write("配置模型其他部分(数据集、损失函数)")

    st.markdown("*Streamlit* is **really** ***cool***.")
    st.markdown('''
        :red[Streamlit] :orange[can] :green[write] :blue[text] :violet[in]
        :gray[pretty] :rainbow[colors].''')
    st.markdown("Here's a bouquet &mdash;\
                :tulip::cherry_blossom::rose::hibiscus::sunflower::blossom:")

    multi = '''If you end a line with two spaces,
    a soft return is used for the next line.

    Two (or more) newline characters in a row will result in a hard return.
    '''
    st.markdown(multi)
    st.warning('This is a warning', icon="⚠️")
    st.info('This is a purely informational message', icon="ℹ️")
    st.success('This is a success message!', icon="✅")
    st.error('This is an error', icon="🚨")

    e = RuntimeError('This is an exception of type RuntimeError')
    st.exception(e)

