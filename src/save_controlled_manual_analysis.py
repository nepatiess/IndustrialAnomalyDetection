from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'results/controlled_experiment/failure_analysis'
notes=[
('Sol üst mumun fitil yakınında küçük maske; PaDiM yerel tepki veriyor.','Küçük kusur ve normal fitil benzerliği','Yüksek çözünürlüklü yerel özellikler'),
('Sol üst mum merkezinde kusur; Baseline tepe noktası maskede.','Yerel tepkinin karar eşiğini aşmaması','Bağımsız doğrulamada yerel skor kalibrasyonu'),
('Sol üst ve sol alt mumların üst kenarlarında iki maske; merkezlerde de tepki var.','Normal merkez ve kenar tepkilerinin baskınlığı','Çok ölçekli kenar özellikleri'),
('Sağ alt mumun alt kenarında kavisli maske; PaDiM tepesi maskede.','Kenar kusurunun görüntü skorunda zayıf kalması','Kenar odaklı yerel skor'),
('PatchCore haritalarında sol alt mumun alt sınırı, PaDiM haritasında alt görüntü sınırı belirgin.','Arka plan ve sınır duyarlılığı','Nesne bölgesi maskeleme'),
('İki PatchCore modelinde mum merkezleri ve sol sınırda tepkiler.','Normal fitil ve arka plan çeşitliliği','Normal örnek çeşitliliği'),
('PatchCore haritalarında sol görüntü sınırı ve mum merkezleri belirgin.','Normal kenar ve aydınlatma farklılıkları','Arka plan izolasyonu'),
('İki PatchCore modelinde üst sınır ve mum merkezlerinde tepki.','Normal sınır özelliklerinin yüksek skor üretmesi','Nesne odaklı skor'),
('Üst orta-sol kapsülde noktasal maske; PatchCore tepkileri kapsüllere yayılmış.','Küçük kusurun normal yüzey tepkilerinden ayrışmaması','Kapsül bazlı yerel analiz'),
('Alt-sol kapsülde küçük maske; Baseline tepesi maskede.','Yerel tepkinin eşik altında kalması','Bağımsız doğrulamada bölgesel skor'),
('Orta-sol kapsülde noktasal maske; diğer kapsüllerde de güçlü göreli tepkiler.','Küçük kusur ve normal yansımaların benzerliği','Yüksek çözünürlüklü özellikler'),
('Alt-orta kapsülde küçük maske; PaDiM tepkisi yakınında fakat tepe maskenin dışında.','Yerel kusurun çevre tepkilerinden ayrışmaması','Daha küçük özellik yamaları'),
('PatchCore tepkileri kapsüllere yayılmış; PaDiM alt görüntü sınırında belirgin.','Normal yüzey ve arka plan çeşitliliği','Nesne maskeleme ve normal çeşitlilik'),
('İki PatchCore modelinde özellikle üst kapsüllerde belirgin tepki.','Normal yönelim ve yansıma farklılıkları','Normal yönelim çeşitliliğini artırma'),
('Lighting normal kapsül bölgelerinde tepki veriyor; diğer iki model doğru.','Normal özellik dağılımının eşik çevresinde değişmesi','Bağımsız doğrulamada kalibrasyon kararlılığı'),
('Lighting skoru eşikten yaklaşık 0.003 yüksek; normal kapsüllerde yaygın tepki.','Karar sınırına yakın normal örnek','Bağımsız doğrulamada eşik hassasiyeti'),
('Kartın altındaki tek ince pin maskesi; PaDiM tepesi maskede.','İnce pin kusurunun görüntü skorunda zayıf kalması','Pin odaklı yüksek çözünürlük'),
('Kart altında iki ince pin maskesi; kart köşeleri ve sensörlerde de tepki.','Normal bileşen tepkilerinin kusurla rekabet etmesi','Pin bazlı yerel analiz'),
('Kart alt-orta bağlantı bölgesinde küçük maske; PaDiM arka planda da tepki veriyor.','Küçük bağlantı kusuru ve arka plan etkisi','Kart ve bağlantı bölgesi izolasyonu'),
('Alt-orta bağlantı bölgesinde maske; PaDiM sağ sensörde belirgin tepki veriyor.','Normal sensör dokusunun kusur tepkisini bastırması','Bileşen bazlı özellikler'),
('PaDiM üst pinler, sağ kart kenarı ve alt arka planda tepki veriyor.','Normal konum ve arka plan değişimleri','Geometrik hizalama ve ROI'),
('PaDiM sağ üst görüntü sınırında yoğun tepki veriyor.','Arka plan sınır duyarlılığı','ROI maskeleme'),
('Kartın sağındaki koyu arka plan izi PaDiM haritasında belirgin.','Nesne dışı izlerin anomali olarak algılanması','Kart bölgesini izole etme'),
('PaDiM sağ alt görüntü köşesinde yoğun tepki veriyor.','Arka plan köşe etkisi','ROI maskeleme')]

def main():
 p=folder/'selected_cases.csv'; c=pd.read_csv(p); d=pd.read_csv(folder/'model_failure_details.csv'); vpath=folder/'failure_verification.json'; v=json.loads(vpath.read_text(encoding='utf-8-sig'))
 assert len(c)==24 and set(c.case_id)==set(range(1,25)) and c.filename.nunique()==24
 assert len(d)==72 and not d.duplicated(['case_id','model']).any()
 assert all(v[k] for k in ['passed','prediction_recheck_passed','official_test_manifest_match','fixed_calibrated_thresholds'])
 assert (d.prediction==(d.score>=d.threshold).astype(int)).all()
 assert d.result.isin(['FN','FP']).sum()==v['error_count']==56
 for col in ['manual_observation','possible_cause','proposed_solution']: c[col]=c[col].astype('string').fillna('')
 for case in c.itertuples():
  g=d[d.case_id==case.case_id]; assert len(g)==3 and set(g.model)=={'baseline','lighting','padim'} and (g.filename==case.filename).all() and (g.result==case.failure_type).sum()==case.error_count and (ROOT/case.visualization).is_file()
  obs,cause,solution=notes[case.case_id-1]; failed=g[g.result.isin(['FN','FP'])].model.tolist(); obs+=' Hatalı modeller: '+', '.join(failed)+'.'
  if case.label==1: obs+=f' Maske alanı: %{g.defect_area_ratio.iloc[0]*100:.4f}. Tepe maskede: '+(', '.join(g.loc[g.peak_inside_defect==True,'model']) or 'hiçbiri')+'.'
  c.loc[c.case_id==case.case_id,['manual_observation','possible_cause','proposed_solution']]=[obs,'Olası neden: '+cause,solution]
 backup=folder/'selected_cases_before_manual.csv'
 if not backup.exists(): backup.write_bytes(p.read_bytes())
 c.to_csv(p,index=False,encoding='utf-8-sig'); v.update(manual_analysis_completed=True,manual_analysis_case_count=24,manual_analysis_note='Visual observations and measured statistics; causes and solutions are hypotheses.'); vpath.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8'); print('MANUAL FAILURE ANALYSIS: PASS - 24 cases, 56 errors')
if __name__=='__main__': main()
