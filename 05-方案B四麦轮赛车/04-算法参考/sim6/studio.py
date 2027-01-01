"""Small local parameter editor. Does not start a server or open any device."""
from dataclasses import replace
from queue import Empty, Queue
from threading import Thread
import random
import tkinter as tk
from tkinter import ttk, messagebox
import webbrowser

POLICY = {'auto':'V5 优先，密堆时开堆', 'sweep':'仅开堆与分堆', 'v5':'仅用 V5 选路', 'idle':'静止对照'}
SCENE = {'match':'常规赛 · 中央随机布棋','drill':'稀疏测试 · 非比赛布棋'}
DRIVE = {'auto':'优先 C 内核','c':'只用 C 内核','python':'简化底盘'}
CHOICES = {'red': POLICY, 'white': POLICY, 'scene':SCENE,'drive':DRIVE}
PAIRS = ('seed','scene','red','white','red_g','white_g','red_minus','white_minus',
         'friction','piece_g','forward','lateral','latency_ms','noise_mm',
         'dropout','packet_loss','gyro_bias','depth','max_gold','drive')
TITLES = ('随机种子','场景','红方策略','白方策略','红车质量 g','白车质量 g','红方常规扣分','白方常规扣分',
          '棋子滑动摩擦系数','棋子质量 g','纵向位移比例','横向位移比例','观测延迟 ms','定位噪声 σ mm',
          '单棋漏测率 0~1','指令丢包率 0~1','陀螺偏置 rad/s','V5 深度 1~3','加赛保护上限','控制方式')


class Studio:
    def __init__(self, root, cfg, drive, out):
        self.root,self.cfg,self.out = root,cfg,out
        self.pending = Queue()
        self.busy = False
        self.path = None
        self.fields = {}
        root.title('光电象棋 · 方案 B 比赛仿真器  V6.0')
        root.configure(bg='#edf3f1')
        root.resizable(False,False)
        root.protocol('WM_DELETE_WINDOW',self.close)
        style = ttk.Style(root)
        if 'clam' in style.theme_names():
            style.theme_use('clam')
        style.configure('.',font=('Microsoft YaHei UI',10))
        style.configure('TLabel',background='#ffffff',foreground='#234046',padding=3)
        style.configure('TFrame',background='#ffffff')
        style.configure('TButton',padding=(10,6))
        style.configure('Start.TButton',foreground='white',background='#007461')
        style.map('Start.TButton',background=[('active','#006153'),('disabled','#627e79')])
        style.configure('Horizontal.TProgressbar',background='#008d77',troughcolor='#deebe8')
        header = tk.Frame(root,bg='#13373c',padx=22,pady=13)
        header.pack(fill='x')
        tk.Label(header,text='光电象棋   /   比赛实验室       V6.0',fg='#ffffff',bg='#13373c',
                 font=('Microsoft YaHei UI',15,'bold')).pack(anchor='w')
        tk.Label(header,text='两车独立决策    ·    120 秒常规赛    ·    平分自动加赛    ·    仅在本机仿真',
                 fg='#c3e2dc',bg='#13373c',font=('Microsoft YaHei UI',10)).pack(anchor='w')
        form = ttk.Frame(root,padding=(14,13))
        form.pack(fill='x',padx=14,pady=(12,0))
        self.initial = dict(vars(cfg),drive=drive,red_g=cfg.masses[0],white_g=cfg.masses[1],
                            red_minus=cfg.deductions[0],white_minus=cfg.deductions[1])
        self.widgets = {}
        for j,(key,title) in enumerate(zip(PAIRS,TITLES,strict=True)):
            col = j%2*2
            row = j//2
            ttk.Label(form,text=title).grid(row=row,column=col,sticky='w',pady=3)
            var = self.fields[key] = tk.StringVar(root)
            if key in CHOICES:
                inp = ttk.Combobox(form,state='readonly',values=list(CHOICES[key].values()),
                                   textvariable=var,width=21,font=('Microsoft YaHei UI',10))
            else:
                inp = ttk.Entry(form,textvariable=var,width=21,font=('Microsoft YaHei UI',10))
            self.widgets[key] = inp
            inp.grid(row=row,column=col+1,sticky='ew',pady=3,padx=(5,14 if col==0 else 0))
        self.reset()
        action = ttk.Frame(root,padding=(16,12))
        action.pack(fill='x',padx=14,pady=(10,14))
        self.status = tk.StringVar(root,'就绪。每场新建目录，回放将用默认浏览器打开。')
        ttk.Label(action,textvariable=self.status).pack(anchor='w')
        self.progress = ttk.Progressbar(action,maximum=100)
        self.progress.pack(fill='x',pady=(5,12))
        self.run_button = ttk.Button(action,text='运行比赛',style='Start.TButton',command=self.start)
        self.run_button.pack(side='right')
        self.open_button = ttk.Button(action,text='打开回放',command=self.open,state='disabled')
        self.open_button.pack(side='right',padx=5)
        self.random_button = ttk.Button(action,text='换个种子',
                                      command=lambda:self.fields['seed'].set(random.randrange(1,10**8)))
        self.random_button.pack(side='left')
        self.reset_button = ttk.Button(action,text='恢复初始值',command=self.reset)
        self.reset_button.pack(side='left',padx=5)

    def close(self):
        if self.busy:
            messagebox.showinfo('正在仿真','请等待本局结果写入后再关闭。')
        else:
            self.root.destroy()

    def reset(self):
        for k,v in self.fields.items():
            val = self.initial[k]
            v.set(CHOICES[k][val] if k in CHOICES else str(val))

    def read(self):
        params = {}
        for k,title in zip(PAIRS,TITLES):
            raw = self.fields[k].get()
            try:
                params[k] = (next(v for v,name in CHOICES[k].items() if raw==name)
                             if k in CHOICES else type(self.initial[k])(raw))
            except (ValueError,StopIteration):
                raise ValueError('请检查 '+title) from None
        drive = params.pop('drive')
        params['masses'] = (params.pop('red_g'),params.pop('white_g'))
        params['deductions'] = (params.pop('red_minus'),params.pop('white_minus'))
        return replace(self.cfg,**params),drive

    def open(self):
        if self.path:
            webbrowser.open(self.path.as_uri())

    def start(self):
        if self.busy:
            return
        try:
            cfg,drive = self.read()
        except ValueError as err:
            messagebox.showerror('参数有误',str(err))
            return
        self.lock(True)
        self.status.set('准备物理引擎与桌面控制器…')
        self.progress['value'] = 0
        Thread(target=self.worker,args=(cfg,drive),daemon=True).start()
        self.root.after(80,self.poll)

    def lock(self, busy):
        self.busy = busy
        for key,w in self.widgets.items():
            w['state'] = 'disabled' if busy else ('readonly' if key in CHOICES else 'normal')
        for w in (self.run_button,self.random_button,self.reset_button):
            w['state'] = 'disabled' if busy else 'normal'
        self.open_button['state'] = 'disabled' if busy or not self.path else 'normal'

    def worker(self, cfg, drive):
        try:
            from .engine import simulate
            from .output import save
            def update(r,t,limit,s):
                self.pending.put(('step',r,t,limit,s))
            result = simulate(cfg,drive,update)
            self.pending.put(('ready',save(result,self.out),result['drive'],result['reason']))
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.pending.put(('error',str(e)))

    def poll(self):
        try:
            while True:
                kind,*args = self.pending.get_nowait()
                if kind=='step':
                    rnd,t,limit,s = args
                    phase = '常规赛' if not rnd else f'加赛 {rnd}'
                    self.status.set(f'{phase}    {t//1000} / {limit//1000} 秒    红 {s[0]}   白 {s[1]}')
                    self.progress['value'] = t/limit*100
                elif kind=='ready':
                    self.path,drive,reason = args
                    self.progress['value'] = 100
                    state = '待裁定' if reason in ('pending','review') else '已完成'
                    self.status.set(f'{state}  ·  {drive}  ·  已保存到 {self.path.parent.name}')
                    self.lock(False)
                    self.open()
                    return
                else:
                    self.lock(False)
                    self.status.set('未完成，请检查参数或依赖。')
                    messagebox.showerror('运行失败',args[0])
                    return
        except Empty:
            self.root.after(80,self.poll)


def show(cfg, drive, out):
    root = tk.Tk()
    Studio(root,cfg,drive,out)
    root.mainloop()
