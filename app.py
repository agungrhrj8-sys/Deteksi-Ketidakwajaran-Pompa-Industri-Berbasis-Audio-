from pathlib import Path
from datetime import datetime
import hashlib
import html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import spectrogram
import streamlit as st
import engine as e
import dataset as ds

st.set_page_config(page_title='PumpSense | Acoustic Monitoring',page_icon='◈',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
:root {--ink:#142b3b;--muted:#607685;--accent:#087f80;}
.stApp {background:#f3f6f7;color:#142b3b;}
html,body,[class*="css"] {font-family:Manrope,Arial,sans-serif;}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {background:#142d3d; border-right:1px solid #284456;}
[data-testid="stSidebar"] * {color:#dbe6eb;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:6px;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:11px 12px;border-radius:9px;transition:background .15s;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#254656;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#235261;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {color:#fff; font-weight:700;}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {display:none;}
[data-testid="stSidebar"] [data-testid="stRadio"] {margin-top:8px;}
.block-container {max-width:1440px;padding-top:2.2rem;padding-bottom:3rem;}
h1,h2,h3 {color:#142b3b;letter-spacing:-.035em;}
h1 {font-size:2.25rem!important;font-weight:800!important;}
h2 {font-size:1.4rem!important;} h3 {font-size:1.06rem!important;}
[data-testid="stMetric"] {background:white;border:1px solid #dce5e9;border-radius:13px;padding:18px 20px;min-height:112px;}
[data-testid="stMetricValue"] {font-size:1.85rem; font-weight:800;color:#153442;}
[data-testid="stMetricLabel"] {color:#526b7b;font-size:.83rem;}
[data-testid="stVerticalBlockBorderWrapper"] {background:white;border-color:#dce5e9!important;border-radius:13px;}
.stButton button,.stDownloadButton button {border-radius:8px;min-height:42px;font-weight:700;}
.stButton button[kind="primary"] {background:#087f80;border-color:#087f80;color:white;}
.brand {display:flex;align-items:center;gap:11px;margin:0 0 26px;}
.brandmark {width:42px;height:42px;border-radius:11px;background:#31c7bb;display:grid;place-items:center;}
.brandname {font-size:23px;font-weight:800;letter-spacing:-1px;color:white!important;line-height:1.05;}
.brandsub {font-size:10px;letter-spacing:.13em;color:#abc0ca!important;margin-top:6px;}
.eyebrow {font-size:10px;font-weight:800;letter-spacing:.16em;color:#087f80;margin-bottom:5px;}
.hero {background:#173747;color:white;border-radius:16px;padding:27px 30px;margin:8px 0 15px;position:relative;overflow:hidden;}
.hero h2 {color:white!important;font-size:1.7rem!important;margin:0 0 7px;}
.hero p {color:#c1d4de;font-size:14px;max-width:690px;margin:0;line-height:1.65;}
.hero .eyebrow {color:#62d8cc;}
.navlabel {font-size:10px;font-weight:800;letter-spacing:.14em;color:#90aab8!important;margin-top:14px;}
.sidenote {font-size:12px;line-height:1.7;color:#b5c9d3!important;border-top:1px solid #395362;padding-top:16px;margin-top:28px;}
.stCaption {color:#607685;}
.statusline {border-left:4px solid var(--status);background:white;border-radius:9px;padding:15px 18px;margin-bottom:12px;}
.statusline strong {color:var(--status);font-size:16px;}
.small {font-size:12px;color:#607685;}
footer {visibility:hidden;}
</style>''',unsafe_allow_html=True)

if 'res' not in st.session_state:
    try: st.session_state.res=e.load_model()
    except Exception as exc:
        st.session_state.res=None; st.warning(f'Model lokal tidak dapat dimuat: {exc}. Latih ulang model.')
if 'folder' not in st.session_state: st.session_state.folder=(st.session_state.res or {}).get('folder',str(e.DATASET/'6_dB_pump'))
res=st.session_state.res

PAGES=['Ringkasan','Dataset','Pelatihan Model','Analisis Audio','Riwayat Pengujian']
with st.sidebar:
    st.markdown('''<div class="brand"><div class="brandmark"><svg width="29" height="29" viewBox="0 0 30 30" fill="none"><path d="M3 15H7L10 7L14 23L18 5L22 19L25 15H28" stroke="#143746" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg></div><div><div class="brandname">PumpSense</div><div class="brandsub">ACOUSTIC MONITORING</div></div></div><div class="navlabel">WORKSPACE</div>''',unsafe_allow_html=True)
    page=st.radio('Navigasi',PAGES,label_visibility='collapsed',key='nav')
    st.markdown('<div class="sidenote"><b>Metode analisis</b><br>DWT · db4 level 5<br>K-Nearest Neighbors<br><br>Dataset MIMII — Pump</div>',unsafe_allow_html=True)
    if st.session_state.get('res'): st.caption('Model tersedia')
    else: st.caption('Model belum tersedia')


def header(kicker,title,description):
    st.markdown(f'<div class="eyebrow">{kicker}</div>',unsafe_allow_html=True)
    st.title(title); st.caption(description)

def go_to(p): st.session_state.nav=p

def metrics(items):
    for col,(label,value) in zip(st.columns(len(items)),items): col.metric(label,value)

def chart(fig,height=300):
    fig.update_layout(height=height,margin=dict(l=15,r=15,t=24,b=15),font=dict(family='Arial',color='#45616f',size=12),paper_bgcolor='white',plot_bgcolor='white',showlegend=False)
    fig.update_xaxes(gridcolor='#e7eef0',zerolinecolor='#dbe6e9')
    fig.update_yaxes(gridcolor='#e7eef0',zerolinecolor='#dbe6e9')
    st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False})

def status_color(status): return {'NORMAL':'#087f68','WASPADA':'#a66d13','INDIKASI ANOMALI':'#bd4545'}.get(status,'#536b78')

def progress_bar():
    bar=st.progress(0,text='Menyiapkan proses...')
    return bar,lambda frac,msg:bar.progress(min(1.,float(frac)),text=msg)

@st.cache_data(show_spinner=False,max_entries=600)
def cached_features(path,mtime,size): return e.file_features(e.read_wav(path)[0])

def features(p):
    stat=p.stat(); return cached_features(str(p),stat.st_mtime_ns,stat.st_size)

if page=='Ringkasan':
    header('MONITORING / OVERVIEW','Ringkasan sistem','Deteksi ketidakwajaran pompa industri melalui karakteristik suara.')
    st.markdown('''<div class="hero"><div class="eyebrow">PUMPSENSE / CONDITION MONITORING</div><h2>Kenali perubahan suara pompa.</h2><p>Analisis sinyal akustik, ekstraksi energi subband wavelet, dan klasifikasi kondisi pompa dalam satu ruang kerja.</p></div>''',unsafe_allow_html=True)
    h=e.history(); c=e.counts(st.session_state.folder)
    metrics([('File normal',str(c['normal'])),('File abnormal',str(c['abnormal'])),('Akurasi file',f"{res['acc_file']:.1%}" if res else '—'),('Total pengujian',str(len(h)))])
    a,b=st.columns([1.45,1])
    with a:
        with st.container(border=True):
            st.subheader('Aktivitas pengujian')
            if h.empty: st.info('Belum ada hasil pengujian. Mulai dari dataset dan pelatihan model.')
            else:
                fig=go.Figure(go.Scatter(x=list(range(1,len(h)+1)),y=h.skor,mode='lines+markers',line=dict(color='#087f80',width=3),fill='tozeroy',fillcolor='rgba(8,127,128,.09)'))
                fig.update_yaxes(range=[0,100],title='Skor normal'); fig.update_xaxes(title='Pengujian'); chart(fig,245)
    with b:
        with st.container(border=True):
            st.subheader('Status sistem'); st.write('**Model:** '+('Siap digunakan' if res else 'Perlu pelatihan'))
            st.write('**Input:** WAV audio'); st.write('**Sampling:** 16 kHz · mono'); st.write('**Metode:** DWT + K-NN'); st.write('**Frame:** 1 s · hop 0,5 s')
            st.button('Mulai analisis' if res else 'Siapkan dataset',type='primary',use_container_width=True,on_click=go_to,args=('Analisis Audio' if res else 'Dataset',))
    st.subheader('Alur pemrosesan')
    for col,(n,title,desc) in zip(st.columns(4),[('01','Akuisisi','Rekaman WAV dan label kondisi.'),('02','Preprocessing','Mono, 16 kHz, segmentasi.'),('03','Ekstraksi fitur','12 energi subband DWT.'),('04','Klasifikasi','K-NN dan indeks normal.')]):
        with col:
            with st.container(border=True): st.caption(n); st.markdown('**'+title+'**'); st.caption(desc)
    st.caption('Skor normal adalah indeks berbasis keluaran model, bukan ukuran kesehatan mekanis tersertifikasi.')

elif page=='Dataset':
    header('DATA MANAGEMENT','Dataset audio','Kelola rekaman normal dan abnormal untuk pelatihan.')
    c=e.counts(st.session_state.folder); metrics([('Normal',str(c['normal'])),('Abnormal',str(c['abnormal'])),('Total WAV',str(sum(c.values())))])
    with st.container(border=True):
        st.subheader('MIMII Pump Dataset')
        st.write('Ambil sebagian rekaman dari arsip Zenodo, tanpa mengunduh seluruh arsip berukuran besar. File dipilih secara merata antar ID mesin.')
        st.markdown('[Buka sumber dataset MIMII di Zenodo](https://zenodo.org/records/3384388)')
        a,b=st.columns(2); archive=a.selectbox('Tingkat noise (SNR)',ds.ARCHIVES,format_func=lambda x:x.replace('_pump.zip','').replace('_',' ')); n=b.number_input('Jumlah WAV per kelas',min_value=4,max_value=500,value=60,step=4)
        dest=e.DATASET/archive.removesuffix('.zip')
        if st.button('Unduh subset dataset',type='primary'):
            bar,cb=progress_bar()
            try:
                ds.download_subset(archive,dest,int(n),cb); st.session_state.folder=str(dest); st.success(f'Dataset siap di {dest}.'); st.rerun()
            except Exception as ex: st.error(f'Unduhan parsial gagal: {ex}. Gunakan arsip ZIP lokal atau folder WAV di bawah. Tidak ada unduhan penuh otomatis.')
    with st.container(border=True):
        st.subheader('Impor data lokal')
        st.caption('Folder dapat berisi subfolder normal/abnormal langsung atau di dalam folder ID mesin.')
        folder=st.text_input('Path folder dataset pada komputer/server',value=st.session_state.folder,key='folder_input_'+hashlib.sha256(st.session_state.folder.encode()).hexdigest()[:12])
        if st.button('Gunakan folder ini'):
            if min(e.counts(folder).values())==0: st.error('Folder harus memiliki WAV di subfolder normal dan abnormal.')
            else: st.session_state.folder=str(Path(folder).expanduser().resolve()); st.rerun()
        z=st.file_uploader('Atau unggah ZIP dataset',type=['zip'],key='zip_upload')
        zpath=st.text_input('Atau path ZIP lokal (untuk arsip besar)',placeholder='C:/dataset/6_dB_pump.zip')
        if st.button('Impor subset ZIP',disabled=not bool(z or zpath)):
            bar,cb=progress_bar()
            try:
                source=z.getvalue() if z else Path(zpath).expanduser(); target=e.DATASET/('import_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
                ds.import_zip(source,target,int(n),cb); st.session_state.folder=str(target); st.rerun()
            except Exception as ex: st.error(str(ex))
        st.code('dataset/\n  id_00/\n    normal/00000000.wav\n    abnormal/00000000.wav',language=None)
    st.caption('Folder aktif: '+st.session_state.folder)
    st.button('Lanjut ke pelatihan',type='primary',on_click=go_to,args=('Pelatihan Model',))

elif page=='Pelatihan Model':
    header('MACHINE LEARNING','Pelatihan model','Konfigurasi K-NN, evaluasi performa, dan penyimpanan model.')
    with st.container(border=True):
        st.subheader('Konfigurasi pelatihan'); st.caption('Dataset aktif: '+st.session_state.folder)
        c=e.counts(st.session_state.folder); st.write(f"{c['normal']} normal · {c['abnormal']} abnormal")
        a,b,d=st.columns(3); max_pc=a.number_input('Maks. WAV per kelas',4,500,60); test=b.slider('Porsi data uji',.10,.50,.30,.05); k=d.slider('Jumlah tetangga (k)',1,21,5,2)
        st.caption('Pembagian data dilakukan per file sebelum frame digabung, untuk menghindari kebocoran frame dari rekaman yang sama.')
        if st.button('Latih model',type='primary',disabled=min(c.values())<4):
            bar,cb=progress_bar()
            try:
                r=e.train(st.session_state.folder,int(max_pc),test,k,cb,features); e.save_model(r); st.session_state.res=r; res=r; st.session_state.pop('analysis',None); st.success('Model berhasil dilatih dan disimpan.')
            except Exception as ex: st.error(str(ex))
        if min(c.values())<4: st.info('Siapkan minimal 4 WAV valid per kelas di menu Dataset.')
    if res:
        st.subheader('Hasil evaluasi model tersimpan')
        metrics([('Akurasi frame',f"{res['acc_frame']:.1%}"),('Akurasi file',f"{res['acc_file']:.1%}"),('F1 abnormal',f"{res['f1'][1]:.3f}"),('Recall abnormal',f"{res['rec'][1]:.3f}")])
        a,b=st.columns([1,1.25])
        with a:
            with st.container(border=True):
                st.subheader('Confusion matrix'); mode=st.radio('Unit evaluasi',['Frame','File'],horizontal=True); cm=res['cm'] if mode=='Frame' else res['cm_file']; fig=go.Figure(go.Heatmap(z=cm,x=['Normal','Abnormal'],y=['Normal','Abnormal'],colorscale=[[0,'#edf5f5'],[1,'#087f80']],text=cm,texttemplate='%{text}',showscale=False)); fig.update_yaxes(autorange='reversed',title='Aktual'); fig.update_xaxes(title='Prediksi'); chart(fig,300)
        with b:
            with st.container(border=True):
                st.subheader('Metrik per kelas (frame)'); st.dataframe(pd.DataFrame({'Kelas':e.LABELS,'Precision':res['prec'],'Recall':res['rec'],'F1-score':res['f1']}).round(3),hide_index=True,use_container_width=True)
                st.write(f"**Data latih:** {res['n_train_files']} file / {res['n_train_frames']} frame")
                st.write(f"**Data uji:** {res['n_test_files']} file / {res['n_test_frames']} frame")
                st.caption(f"k = {res['k']} · {res['trained_at']} · {res['counts']}")
        if res['skipped']:
            with st.expander(f"File dilewati ({len(res['skipped'])})"): st.write('\n'.join(res['skipped']))
        st.download_button('Unduh daftar file uji',pd.DataFrame({'file':res['test_files']}).to_csv(index=False),'held_out_files.csv','text/csv')
        st.button('Lanjut ke analisis audio',type='primary',on_click=go_to,args=('Analisis Audio',))
    else: st.info('Hasil evaluasi tersedia setelah model dilatih.')

elif page=='Analisis Audio':
    header('ACOUSTIC ANALYSIS','Analisis audio pompa','Unggah rekaman untuk mengidentifikasi indikasi anomali.')
    if not res:
        st.info('Latih model terlebih dahulu sebelum melakukan analisis.'); st.button('Buka pelatihan',on_click=go_to,args=('Pelatihan Model',)); st.stop()
    with st.container(border=True):
        a,b=st.columns([2,1]); up=a.file_uploader('Rekaman pompa (.wav)',type=['wav']); source=b.radio('Sumber audio',['Unggah WAV','File uji model'],horizontal=False)
        selected=None
        if source=='File uji model': selected=st.selectbox('Pilih file held-out',res['test_files'],format_func=lambda p:f'{Path(p).parent.name} / {Path(p).name} — {Path(p).parent.parent.name}')
        raw=None; filename=None
        try:
            if source=='File uji model' and selected: raw=Path(selected).read_bytes(); filename=Path(selected).name
            elif up and source=='Unggah WAV': raw=up.getvalue(); filename=up.name
        except OSError as exc: st.error(f'File tidak dapat dibuka: {exc}')
        if raw: st.audio(raw,format='audio/wav')
        run=st.button('Jalankan analisis',type='primary',disabled=not bool(raw))
    key=(hashlib.sha256(raw).hexdigest(),filename,res['model_id'],source) if raw else None
    if run and raw:
        try:
            with st.spinner('Memproses sinyal dan fitur DWT...'):
                y,info=e.read_wav(raw); X,p,score,status=e.predict(res['model'],y)
                row={'waktu':datetime.now().isoformat(timespec='seconds'),'file':filename,'skor':score,'status':status,'frame_anomali':int((p>=.5).sum()),'total_frame':len(p),'model_id':res['model_id'],'sumber':source}
                e.log_result(row); st.session_state.analysis=dict(key=key,y=y,info=info,X=X,p=p,row=row)
        except Exception as ex: st.error(str(ex)); st.session_state.pop('analysis',None)
    result=st.session_state.get('analysis')
    if not result or result['key']!=key:
        st.caption('Pilih WAV berdurasi minimal 1 detik, sampling rate minimal 8 kHz, lalu jalankan analisis.'); st.stop()
    y,info,X,p,row=(result[x] for x in ['y','info','X','p','row']); score,status=row['skor'],row['status']
    st.markdown(f'<div class="statusline" style="--status:{status_color(status)}"><strong>{status}</strong><div class="small">{html.escape(filename)} · {info["durasi_s"]} s · {info["sr_asli"]:,} Hz · {info["kanal"]} kanal</div></div>',unsafe_allow_html=True)
    metrics([('Indeks normal',f'{score:.1f}/100'),('Skor abnormal',f'{100*np.mean(p):.1f}%'),('Frame anomali',f"{row['frame_anomali']}/{len(p)}")]); st.progress(score/100)
    st.caption('Normal ≥ 70 · Waspada 40–69,9 · Indikasi anomali < 40. Indeks bukan persentase kesehatan fisik atau prediksi sisa umur pompa.')
    with st.container(border=True):
        st.subheader('Probabilitas anomali per frame'); fig=go.Figure(go.Scatter(x=np.arange(len(p))*e.HOP_S,y=p,mode='lines+markers',line=dict(color='#087f80',width=2),marker=dict(size=4),fill='tozeroy',fillcolor='rgba(8,127,128,.10)')); fig.add_hline(y=.5,line_dash='dash',line_color='#b56828'); fig.update_yaxes(range=[0,1.05],title='P(abnormal)'); fig.update_xaxes(title='Waktu awal frame (s)'); chart(fig,280)
    tab1,tab2,tab3,tab4=st.tabs(['Waveform','Spektrum','Spektrogram','Fitur DWT'])
    with tab1:
        step=max(1,len(y)//12000); fig=go.Figure(go.Scattergl(x=np.arange(0,len(y),step)/e.TARGET_SR,y=y[::step],mode='lines',line=dict(color='#087f80',width=1))); fig.update_xaxes(title='Waktu (s)'); fig.update_yaxes(title='Amplitudo'); chart(fig,300)
    with tab2:
        f=np.fft.rfftfreq(len(y),1/e.TARGET_SR); mag=np.abs(np.fft.rfft(y*np.hanning(len(y)))); stride=max(1,len(f)//12000); fig=go.Figure(go.Scattergl(x=f[::stride],y=20*np.log10(mag[::stride]+1e-9),mode='lines',line=dict(color='#21667d',width=1))); fig.update_xaxes(title='Frekuensi (Hz)'); fig.update_yaxes(title='Magnitudo (dB)'); chart(fig,300)
    with tab3:
        f,t,S=spectrogram(y,e.TARGET_SR,nperseg=512,noverlap=256); stride=max(1,len(t)//1200); fig=go.Figure(go.Heatmap(x=t[::stride],y=f,z=10*np.log10(S[:,::stride]+1e-12),colorscale='Viridis',colorbar=dict(title='dB'))); fig.update_xaxes(title='Waktu (s)'); fig.update_yaxes(title='Frekuensi (Hz)'); chart(fig,350)
    with tab4:
        df=e.feature_table(X,p); fig=go.Figure(go.Bar(x=e.BANDS,y=X[:,:6].mean(axis=0),marker_color='#087f80')); fig.update_yaxes(title='Rata-rata energi relatif'); chart(fig,240); st.dataframe(df.round(4),hide_index=True,use_container_width=True)
    a,b=st.columns(2); a.download_button('Unduh ringkasan CSV',pd.DataFrame([row]).to_csv(index=False),'ringkasan_pengujian.csv','text/csv'); b.download_button('Unduh fitur per frame',e.feature_table(X,p).to_csv(index=False),'fitur_dwt.csv','text/csv')

else:
    header('TEST RECORDS','Riwayat pengujian','Telusuri dan ekspor hasil analisis yang tersimpan.')
    h=e.history(); metrics([('Total pengujian',str(len(h))),('Normal',str((h.status=='NORMAL').sum())),('Waspada',str((h.status=='WASPADA').sum())),('Indikasi anomali',str((h.status=='INDIKASI ANOMALI').sum()))])
    with st.container(border=True):
        st.subheader('Log analisis'); a,b=st.columns([2,1]); query=a.text_input('Cari nama file'); status=b.selectbox('Filter status',['Semua','NORMAL','WASPADA','INDIKASI ANOMALI']); view=h.copy()
        if query: view=view[view.file.astype(str).str.contains(query,case=False,regex=False)]
        if status!='Semua': view=view[view.status==status]
        if view.empty: st.info('Tidak ada pengujian yang sesuai.')
        else: st.dataframe(view.iloc[::-1],hide_index=True,use_container_width=True)
        st.download_button('Ekspor riwayat CSV',view.to_csv(index=False),'histori_pengujian.csv','text/csv',disabled=view.empty)
