import pyarrow.parquet as pq,numpy as np,collections
f=pq.ParquetFile('sp/data/test-00000-of-00001.parquet');M=[n for n in f.schema_arrow.names if n[:3] in('aws','ope','wxa')]
S=[];I=[];O=[];E=[]
for b in f.iter_batches(500,columns=['dataset','dataset_level']+[f'{m}.{k}' for m in M for k in('score','num_input_tokens','num_output_tokens')]):
    E+=b.column('dataset').to_pylist();g=lambda k:np.array([[np.nan if x[k] is None else x[k] for x in b.column(m).to_pylist()] for m in M],float).T
    S.append(g('score'));I.append(g('num_input_tokens'));O.append(g('num_output_tokens'))
S,I,O=map(np.concatenate,(S,I,O));E=np.array(E);print(M,collections.Counter(E.tolist()),np.isnan(S).sum(),np.isnan(O).sum(),np.unique(S[~np.isnan(S)])[:8])
np.savez('sp.npz',S=S,I=I,O=O,E=E,M=np.array(M));print(np.nanmean(S,0).round(2),np.nanmean(O,0).round())
