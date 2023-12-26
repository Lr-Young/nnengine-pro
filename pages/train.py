import streamlit as st
from streamlit_extras.switch_page_button import switch_page

from lightGE.compoment.controller import Controller

title = 'Parameter Config'
st.set_page_config(page_title=title, page_icon=":eyeglasses:")

if 'controller' not in st.session_state:
    st.session_state.controller = Controller()

if 'optimizer_parameter_dict' not in st.session_state:
    st.session_state.optimizer_parameter_dict = dict()
    st.session_state.optimizer_parameter_dict['__configured'] = ''

if 'scheduler_parameter_dict' not in st.session_state:
    st.session_state.scheduler_parameter_dict = dict()
    st.session_state.scheduler_parameter_dict['__configured'] = ''

if 'tmp_milestones' not in st.session_state:
    st.session_state.tmp_milestones = set()

with st.sidebar:
    st.header('超参数设置', divider='rainbow')

    lr = st.number_input("**学习率**", min_value=0.00001, value=0.1, placeholder='[请输入参数]')

    optimizer = st.selectbox("**优化器**", ('SGD', 'Adam', 'AdaGrad', 'RMSprop', 'SGDMomentum'))

    match optimizer:
        case 'SGD':
            st.session_state.optimizer_parameter_dict['__configured'] = 'SGD'
        case 'Adam':
            with st.form('Adam_parameters'):
                st.write("**请选择Adam优化器的参数**")
                beta1 = st.number_input("**beta1**", min_value=1e-10, max_value=1 - 1e-10, value=0.9,
                                        placeholder='[请输入参数]')
                beta2 = st.number_input("**beta2**", min_value=1e-10, max_value=1 - 1e-10, value=0.9999,
                                        placeholder='[请输入参数]')
                eps = st.number_input("**eps**", min_value=1e-20, value=1e-8, format='%e', placeholder='[请输入参数]')
                submitted = st.form_submit_button('确认')
                if submitted:
                    st.session_state.optimizer_parameter_dict['beta'] = (beta1, beta2)
                    st.session_state.optimizer_parameter_dict['eps'] = eps
                    st.session_state.optimizer_parameter_dict['__configured'] = 'Adam'
                if st.session_state.optimizer_parameter_dict['__configured'] == 'Adam':
                    st.success("Adam优化器的参数配置完成", icon="✅")
                    st.write(f"参数如下：\nbeta={st.session_state.optimizer_parameter_dict['beta']}\n"
                             f"eps={st.session_state.optimizer_parameter_dict['eps']}")
        case 'AdaGrad':
            with st.form('AdaGrad_parameters'):
                st.write("**请选择AdaGrad优化器的参数**")
                eps = st.number_input("**eps**", min_value=1e-20, value=1e-8, format='%e', placeholder='[请输入参数]')
                submitted = st.form_submit_button('确认')
                if submitted:
                    st.session_state.optimizer_parameter_dict['eps'] = eps
                    st.session_state.optimizer_parameter_dict['__configured'] = 'AdaGrad'
                if st.session_state.optimizer_parameter_dict['__configured'] == 'AdaGrad':
                    st.success("AdaGrad优化器的参数配置完成", icon="✅")
                    st.write(f"参数如下：\n"
                             f"eps={st.session_state.optimizer_parameter_dict['eps']}")
        case 'RMSprop':
            with st.form('RMSprop_parameters'):
                st.write("**请选择RMSprop优化器的参数**")
                beta = st.number_input("**beta**", min_value=1e-10, max_value=1 - 1e-10, value=0.9,
                                        placeholder='[请输入参数]')
                eps = st.number_input("**eps**", min_value=1e-20, value=1e-8, format='%e', placeholder='[请输入参数]')
                submitted = st.form_submit_button('确认')
                if submitted:
                    st.session_state.optimizer_parameter_dict['beta'] = beta
                    st.session_state.optimizer_parameter_dict['eps'] = eps
                    st.session_state.optimizer_parameter_dict['__configured'] = 'RMSprop'
                if st.session_state.optimizer_parameter_dict['__configured'] == 'RMSprop':
                    st.success("RMSprop优化器的参数配置完成", icon="✅")
                    st.write(f"参数如下：\n"
                             f"beta={st.session_state.optimizer_parameter_dict['beta']}\n"
                             f"eps={st.session_state.optimizer_parameter_dict['eps']}")
        case 'SGDMomentum':
            with st.form('SGDMomentum_parameters'):
                st.write("**请选择SGDMomentum优化器的参数**")
                momentum = st.number_input("**momentum**", min_value=1e-10, max_value=1 - 1e-10, value=0.9,
                                           placeholder='[请输入参数]')
                submitted = st.form_submit_button('确认')
                if submitted:
                    st.session_state.optimizer_parameter_dict['momentum'] = momentum
                    st.session_state.optimizer_parameter_dict['__configured'] = 'SGDMomentum'
                if st.session_state.optimizer_parameter_dict['__configured'] == 'SGDMomentum':
                    st.success("SGDMomentum优化器的参数配置完成", icon="✅")
                    st.write(f"参数如下：\n"
                             f"momentum={st.session_state.optimizer_parameter_dict['momentum']}")

    scheduler = st.selectbox("**调度器**", ('MultiStepLR', 'StepLR', 'Exponential', 'Cosine', 'ReduceLROnPlateau'))
    match scheduler:
        case 'MultiStepLR':
            with st.form('MultiStepLR_parameters'):
                st.write("**请选择MultiStepLR调度器的参数**")
                lr_decay = st.number_input("**lr_decay**", min_value=1e-10, max_value=1 - 1e-10, value=0.1,
                                           placeholder='[请输入参数]')
                milestone = st.number_input("**选择要添加的milestone**", min_value=1, value=1,
                                            placeholder='[请输入参数]')
                added = st.form_submit_button("**添加**")
                if added:
                    st.session_state.tmp_milestones.add(milestone)
                st.write(f'当前选择的milestones为\n{sorted(st.session_state.tmp_milestones)}')
                submitted = st.form_submit_button('**确认**')
                if submitted:
                    st.session_state.scheduler_parameter_dict['lr_decay'] = lr_decay
                    st.session_state.scheduler_parameter_dict['milestones'] = sorted(st.session_state.tmp_milestones)
                    st.session_state.tmp_milestones.clear()
                    st.session_state.scheduler_parameter_dict['__configured'] = "MultiStepLR"
                if st.session_state.scheduler_parameter_dict['__configured'] == "MultiStepLR":
                    st.success("MultiStepLR调度器的参数配置完成", icon="✅")
                    st.write(f"参数如下：\n"
                             f"lr_decay={st.session_state.scheduler_parameter_dict['lr_decay']}\n"
                             f"milestones={st.session_state.scheduler_parameter_dict['milestones']}")
        case 'StepLR':
            with st.form('StepLR_parameters'):
                st.write("**请选择StepLR调度器的参数**")
                lr_decay = st.number_input("**lr_decay**", min_value=1e-10, max_value=1 - 1e-10, value=0.1,
                                           placeholder='[请输入参数]')
                step_size = st.number_input('**step_size**', min_value=1, value=1, placeholder='[请输入参数]')
                submitted = st.form_submit_button('确认')
                if submitted:
                    st.session_state.scheduler_parameter_dict['lr_decay'] = lr_decay
                    st.session_state.scheduler_parameter_dict['step_size'] = step_size
                    st.session_state.scheduler_parameter_dict['__configured'] = 'StepLR'
                if st.session_state.scheduler_parameter_dict['__configured'] == 'StepLR':
                    st.success("StepLR调度器的参数配置完成", icon="✅")
                    st.write(f"参数如下：\n"
                             f"lr_decay={st.session_state.scheduler_parameter_dict['lr_decay']}\n"
                             f"step_size={st.session_state.scheduler_parameter_dict['step_size']}")
        case 'Exponential':
            with st.form('Exponential_parameters'):
                st.write("**请选择Exponential调度器的参数**")
                lr_decay = st.number_input("**lr_decay**", min_value=1e-10, max_value=1 - 1e-10, value=0.1,
                                           placeholder='[请输入参数]')
                submitted = st.form_submit_button('确认')
                if submitted:
                    st.session_state.scheduler_parameter_dict['lr_decay'] = lr_decay
                    st.session_state.scheduler_parameter_dict['__configured'] = 'Exponential'
                if st.session_state.scheduler_parameter_dict['__configured'] == 'Exponential':
                    st.success("Exponential调度器的参数配置完成", icon="✅")
                    st.write(f"参数如下：\n"
                             f"lr_decay={st.session_state.scheduler_parameter_dict['lr_decay']}")
        case 'Cosine':
            with st.form('Cosine_parameters'):
                st.write("**请选择Cosine调度器的参数**")
                T_max = st.number_input("**T_max**", min_value=1, value=1, placeholder='[请输入参数]')
                eta_min = st.number_input('**eta_min**', min_value=0.0, value=0.0, placeholder='[请输入参数]')
                submitted = st.form_submit_button('确认')
                if submitted:
                    st.session_state.scheduler_parameter_dict['T_max'] = T_max
                    st.session_state.scheduler_parameter_dict['eta_min'] = eta_min
                    st.session_state.scheduler_parameter_dict['__configured'] = 'Cosine'
                if st.session_state.scheduler_parameter_dict['__configured'] == 'Cosine':
                    st.success("Cosine调度器的参数配置完成", icon="✅")
                    st.write(f"参数如下：\n"
                             f"T_max={st.session_state.scheduler_parameter_dict['T_max']}\n"
                             f"eta_min={st.session_state.scheduler_parameter_dict['eta_min']}")
        case 'ReduceLROnPlateau':
            with st.form('ReduceLROnPlateau_parameters'):
                st.write("**请选择ReduceLROnPlateau调度器的参数**")
                lr_decay = st.number_input("**lr_decay**", min_value=1e-10, max_value=1 - 1e-10, value=0.1,
                                           placeholder='[请输入参数]')
                patience = st.number_input('**patience**', min_value=1, value=1, placeholder='[请输入参数]')
                submitted = st.form_submit_button('确认')
                if submitted:
                    st.session_state.scheduler_parameter_dict['lr_decay'] = lr_decay
                    st.session_state.scheduler_parameter_dict['patience'] = patience
                    st.session_state.scheduler_parameter_dict['__configured'] = 'ReduceLROnPlateau'
                if st.session_state.scheduler_parameter_dict['__configured'] == 'ReduceLROnPlateau':
                    st.success("ReduceLROnPlateau调度器的参数配置完成", icon="✅")
                    st.write(f"参数如下：\n"
                             f"lr_decay={st.session_state.scheduler_parameter_dict['lr_decay']}\n"
                             f"patience={st.session_state.scheduler_parameter_dict['patience']}")

    loss_func = st.selectbox("**损失函数**", ('nll_loss', 'mseLoss', 'maeLoss', 'crossEntropyLoss', 'huberLoss'))
    epochs = st.number_input("**训练轮次**", min_value=1, value=5, placeholder="[请输入参数]")
    batch_size = st.number_input("**批处理大小**", min_value=1, value=10, placeholder='[请输入参数]')

    finished_configuration = st.button("**完成配置**", type='primary')
    if finished_configuration:
        if not lr:
            st.error("请配置学习率！", icon="🚨")
        elif not optimizer or optimizer != st.session_state.optimizer_parameter_dict['__configured']:
            st.error("请配置优化器！", icon="🚨")
        elif not scheduler or scheduler != st.session_state.scheduler_parameter_dict['__configured']:
            st.error("请配置调度器！", icon="🚨")
        elif not loss_func:
            st.error("请配置损失函数！", icon="🚨")
        elif not epochs:
            st.error("请配置迭代伦茨！", icon="🚨")
        elif not batch_size:
            st.error("请配置批处理大小！", icon="🚨")
        else:
            st.session_state.controller.config_hyper_parameters(
                lr=lr,
                optimizer=optimizer,
                scheduler=scheduler,
                loss_func=loss_func,
                epochs=epochs,
                batch_size=batch_size,
                optimizer_parameter_dict=st.session_state.optimizer_parameter_dict,
                scheduler_parameter_dict=st.session_state.scheduler_parameter_dict)
            st.session_state.optimizer_parameter_dict.clear()
            st.session_state.scheduler_parameter_dict.clear()
            st.session_state.optimizer_parameter_dict['__configured'] = ''
            st.session_state.scheduler_parameter_dict['__configured'] = ''

            st.success("超参数配置完成！", icon="✅")


classification_tab, MNIST_tab, MachineTranslation_tab = st.tabs(['分类任务', 'MNIST分类任务', '机器翻译'])
with classification_tab:
    st.write("一般的分类任务")

with MNIST_tab:
    st.write("MNIST数据集分类任务")
    switch = st.button("MNIST数据集分类")
    if switch:
        switch_page("Minist Train")

with MachineTranslation_tab:
    st.write("机器翻译任务")
    switch = st.button("机器翻译")
    if switch:
        switch_page("Transformer Train")
