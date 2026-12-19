import numpy as np
# kNN selection-stage accuracies on emotion_label2 (9 classes), k=1,2,3, from the original thesis (Table 4.1); excerpts in Tables 7-8 of the paper
# (model, CS1,FS1,RT1, CS2,FS2,RT2, CS3,FS3,RT3)
D = [
("paraphrase-mpnet",              .8056,.8056,.7987, .7267,.8056,.7987, .7751,.8053,.7940),
("multilingual-paraphrase-mpnet", .7836,.7836,.7736, .6993,.7836,.7736, .7567,.7827,.7687),
("roberta",                       .8031,.8031,.8000, .7329,.8031,.8000, .7918,.8104,.7998),
("distilbert",                    .7722,.7722,.7658, .6973,.7722,.7658, .7589,.7807,.7756),
("bert-base-uncased",             .6364,.6364,.5462, .5396,.6364,.5462, .5829,.6358,.5640),
("all-MiniLM-L6-v2",              .7273,.7273,.6907, .6500,.7273,.6907, .7004,.7378,.7091),
("all-MPNet-base-v2",             .7993,.7993,.7869, .7156,.7993,.7869, .7738,.8027,.7949),
("paraphrase-distilroberta-base-v1",.7924,.7924,.7953,.7164,.7924,.7953,.7722,.8002,.8011),
("multi-qa-mpnet-base-dot-v1",    .8064,.8064,.7949, .7413,.8064,.7949, .7947,.8160,.8109),
("stsb-roberta-large",            .7602,.7602,.7529, .6851,.7602,.7529, .7442,.7684,.7580),
("distiluse-base-multilingual",   .7547,.7547,.7293, .6558,.7547,.7293, .7247,.7567,.7407),
("sentence-t5-large",             .8369,.8369,.8131, .7760,.8369,.8131, .8229,.8433,.8238),
]
n=len(D)
cs1=np.array([r[1] for r in D]); fs1=np.array([r[2] for r in D]); rt1=np.array([r[3] for r in D])
cs2=np.array([r[4] for r in D]); fs2=np.array([r[5] for r in D]); rt2=np.array([r[6] for r in D])
cs3=np.array([r[7] for r in D]); fs3=np.array([r[8] for r in D]); rt3=np.array([r[9] for r in D])

print("MODELS:", n)
print("1) CS(k=1) == FS(k=1):            %d/%d" % ((cs1==fs1).sum(), n))
print("2) FS(k=2) == FS(k=1):            %d/%d" % ((fs2==fs1).sum(), n))
print("3) RT(k=2) == RT(k=1):            %d/%d" % ((rt2==rt1).sum(), n))
print("4) CS(k=2) <  CS(k=1):            %d/%d" % ((cs2<cs1).sum(), n))
print("5) CS(k=3) >  CS(k=2) (recovery): %d/%d" % ((cs3>cs2).sum(), n))
print("6) CS(k=3) <  CS(k=1):            %d/%d" % ((cs3<cs1).sum(), n))
drop2 = cs1-cs2; drop3 = cs1-cs3
print("\nCS drop at k=2: min %.4f  max %.4f  mean %.4f" % (drop2.min(), drop2.max(), drop2.mean()))
print("CS drop at k=3: min %.4f  max %.4f  mean %.4f" % (drop3.min(), drop3.max(), drop3.mean()))
print("ratio drop(k=3)/drop(k=2): mean %.3f" % (drop3/drop2).mean())
err = 1-cs1
r = np.corrcoef(err, drop2)[0,1]
print("\ncorrelation between error rate at k=1 and drop at k=2: r = %.3f" % r)
# estimate of the tie rate at k=2: if on a tie the nearest neighbour is correct with prob. q1
# and the arbitrary rule with prob. q2, drop = p*(q1-q2). With q1-q2 = 0.5 -> p = 2*drop
print("implied tie rate at k=2 (assuming q1-q2=0.5): %.1f%%-%.1f%% (mean %.1f%%)"
      % (200*drop2.min(), 200*drop2.max(), 200*drop2.mean()))
