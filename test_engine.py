import tempfile, unittest, zipfile
from pathlib import Path
import numpy as np
import soundfile as sf
import engine as e
import dataset as ds

class PipelineTest(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); rng=np.random.default_rng(12); t=np.arange(32000)/16000
            for label,hz in [('normal',180),('abnormal',3000)]:
                folder=root/'id_00'/label; folder.mkdir(parents=True)
                for i in range(8):
                    y=.35*np.sin(2*np.pi*(hz+3*i)*t)+.02*rng.normal(size=len(t)); sf.write(folder/f'{i}.wav',y,16000)
            self.assertEqual(e.counts(root),{'normal':8,'abnormal':8})
            r=e.train(root,8,.25,3)
            self.assertEqual(r['n_train_files'],12); self.assertEqual(r['n_test_files'],4)
            y,info=e.read_wav(r['test_files'][0]); X,p,s,status=e.predict(r['model'],y)
            self.assertEqual(X.shape,(3,12)); self.assertTrue(np.isfinite(X).all()); self.assertTrue(np.allclose(X[:,:6].sum(axis=1),1)); self.assertTrue(0<=s<=100); self.assertIn(status,['NORMAL','WASPADA','INDIKASI ANOMALI'])
            self.assertEqual(len(e.feature_table(X,p)),3)
            zpath=root/'sample.zip'
            with zipfile.ZipFile(zpath,'w') as z:
                for pth,_ in e.list_files(root): z.write(pth,pth.relative_to(root).as_posix())
            dest=root/'subset'; ds.import_zip(zpath,dest,4,lambda *a:None); self.assertEqual(e.counts(dest),{'normal':4,'abnormal':4})
    def test_reject_short(self):
        import io
        buf=io.BytesIO(); sf.write(buf,np.zeros(100),16000,format='WAV'); self.assertRaises(ValueError,e.read_wav,buf.getvalue())
    def test_fallback_wavelet_dimensions(self):
        x=np.arange(16000,dtype=float); coeff=e.wavelet_coeffs(x); self.assertEqual(len(coeff),6); self.assertEqual([len(c) for c in coeff],[506,506,1006,2006,4005,8003])

if __name__=='__main__': unittest.main()
