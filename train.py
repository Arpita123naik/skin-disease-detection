import os
import glob
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight

IMG_SIZE=224
BATCH=4
EPOCHS_SEG=30
EPOCHS_CLF=40

CLASS_DIR="dataset"
MASK_ROOT="segmentation/masks"
ROI_DIR="segmentation/roi"
MASK_RESIZED_DIR="segmentation/masks_resized"
AUTO_MASK_DIR="segmentation/masks_auto"

os.makedirs(MASK_ROOT,exist_ok=True)
os.makedirs(ROI_DIR,exist_ok=True)
os.makedirs(MASK_RESIZED_DIR,exist_ok=True)
os.makedirs(AUTO_MASK_DIR,exist_ok=True)

# ------------------------------------------------
# DATA AUGMENTATION
# ------------------------------------------------

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1)
])

# ------------------------------------------------
# FILE LIST
# ------------------------------------------------

def list_files(f,exts=(".jpg",".jpeg",".png")):
    r=[]
    for e in exts:
        r+=glob.glob(os.path.join(f,"**","*"+e),recursive=True)
    return sorted(r)

# ------------------------------------------------
# FIND MASK
# ------------------------------------------------

def find_mask(img,root):
    b=os.path.splitext(os.path.basename(img))[0]
    for e in(".png",".jpg",".jpeg"):
        p=os.path.join(root,b+e)
        if os.path.exists(p): return p
    return None

# ------------------------------------------------
# AUTO MASK GENERATION
# ------------------------------------------------

def auto_create_mask(img,out):

    im=cv2.imread(img)
    if im is None: return False

    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    g=cv2.GaussianBlur(g,(5,5),0)

    _,t=cv2.threshold(g,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)

    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    c=cv2.morphologyEx(t,cv2.MORPH_CLOSE,k,iterations=2)
    o=cv2.morphologyEx(c,cv2.MORPH_OPEN,k,iterations=1)

    if np.sum(o)==0: return False

    cv2.imwrite(out,o)

    return True

# ------------------------------------------------
# ROI GENERATION
# ------------------------------------------------

def generate_rois():

    classes=sorted([d for d in os.listdir(CLASS_DIR)
                    if os.path.isdir(os.path.join(CLASS_DIR,d))])

    for c in classes:

        src=os.path.join(CLASS_DIR,c)
        rdir=os.path.join(ROI_DIR,c)
        mdir=os.path.join(MASK_RESIZED_DIR,c)

        os.makedirs(rdir,exist_ok=True)
        os.makedirs(mdir,exist_ok=True)

        for p in list_files(src):

            f=os.path.basename(p)
            m=find_mask(p,MASK_ROOT)

            if m is None:

                ao=os.path.join(AUTO_MASK_DIR,f)

                if auto_create_mask(p,ao):
                    m=ao
                else:
                    continue

            img=cv2.imread(p)
            mask=cv2.imread(m,cv2.IMREAD_GRAYSCALE)

            if img is None or mask is None: continue

            _,mb=cv2.threshold(mask,127,255,cv2.THRESH_BINARY)

            nz=cv2.findNonZero(mb)
            if nz is None: continue

            x,y,w,h=cv2.boundingRect(nz)

            roi=img[y:y+h,x:x+w]
            m2=mb[y:y+h,x:x+w]

            roi=cv2.resize(roi,(IMG_SIZE,IMG_SIZE))
            m2=cv2.resize(m2,(IMG_SIZE,IMG_SIZE),
                          interpolation=cv2.INTER_NEAREST)

            cv2.imwrite(os.path.join(rdir,f),roi)
            cv2.imwrite(os.path.join(mdir,f),m2)

# ------------------------------------------------
# DICE LOSS (Improvement)
# ------------------------------------------------

def dice_loss(y_true,y_pred):

    smooth=1

    y_true_f=tf.reshape(y_true,[-1])
    y_pred_f=tf.reshape(y_pred,[-1])

    intersection=tf.reduce_sum(y_true_f*y_pred_f)

    return 1-(2.*intersection+smooth) / (
        tf.reduce_sum(y_true_f)+tf.reduce_sum(y_pred_f)+smooth
    )

# ------------------------------------------------
# U-NET
# ------------------------------------------------

def build_unet():

    i=layers.Input((IMG_SIZE,IMG_SIZE,3))

    c1=layers.Conv2D(32,3,padding="same",activation="relu")(i)
    c1=layers.Conv2D(32,3,padding="same",activation="relu")(c1)
    p1=layers.MaxPool2D()(c1)

    c2=layers.Conv2D(64,3,padding="same",activation="relu")(p1)
    c2=layers.Conv2D(64,3,padding="same",activation="relu")(c2)
    p2=layers.MaxPool2D()(c2)

    b=layers.Conv2D(128,3,padding="same",activation="relu")(p2)

    u1=layers.UpSampling2D()(b)
    u1=layers.Concatenate()([u1,c2])

    c3=layers.Conv2D(64,3,padding="same",activation="relu")(u1)

    u2=layers.UpSampling2D()(c3)
    u2=layers.Concatenate()([u2,c1])

    c4=layers.Conv2D(32,3,padding="same",activation="relu")(u2)

    o=layers.Conv2D(1,1,activation="sigmoid")(c4)

    return tf.keras.Model(i,o)

# ------------------------------------------------
# TRANSFORMER BLOCK
# ------------------------------------------------

def transformer_block(x):

    attn=layers.MultiHeadAttention(num_heads=4,key_dim=64)(x,x)

    x=layers.Add()([x,attn])
    x=layers.LayerNormalization()(x)

    ffn=layers.Dense(128,activation="relu")(x)
    ffn=layers.Dense(64)(ffn)

    x=layers.Add()([x,ffn])
    x=layers.LayerNormalization()(x)

    return x

# ------------------------------------------------
# HYBRID MODEL
# ------------------------------------------------

def build_hybrid(n):

    i=layers.Input((IMG_SIZE,IMG_SIZE,3))
    m=layers.Input((IMG_SIZE,IMG_SIZE,1))

    x=data_augmentation(i)
    x=x*m

    base=tf.keras.applications.EfficientNetB0(
        include_top=False,
        input_shape=(IMG_SIZE,IMG_SIZE,3),
        weights="imagenet"
    )

    f=base(x)

    patches=layers.Reshape((-1,f.shape[-1]))(f)

    vit=transformer_block(patches)
    vit=transformer_block(vit)

    g=layers.GlobalAveragePooling1D()(vit)

    d=layers.Dense(256,activation="relu")(g)
    d=layers.Dropout(0.4)(d)

    o=layers.Dense(n,activation="softmax")(d)

    return tf.keras.Model([i,m],o),base

# ------------------------------------------------
# LOAD DATA
# ------------------------------------------------

def clf_ds():

    fps=[]
    lbs=[]

    cs=sorted([d for d in os.listdir(ROI_DIR)
               if os.path.isdir(os.path.join(ROI_DIR,d))])

    for i,c in enumerate(cs):
        for f in list_files(os.path.join(ROI_DIR,c)):
            fps.append(f)
            lbs.append(i)

    images=[]
    masks=[]
    labels=[]

    for idx,p in enumerate(fps):

        im=cv2.imread(p)
        im=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
        im=cv2.resize(im,(IMG_SIZE,IMG_SIZE))
        im=im.astype(np.float32)/255.0

        cname=os.path.basename(os.path.dirname(p))
        fname=os.path.basename(p)

        mp=os.path.join(MASK_RESIZED_DIR,cname,fname)

        if os.path.exists(mp):
            mask=cv2.imread(mp,cv2.IMREAD_GRAYSCALE)
            mask=cv2.resize(mask,(IMG_SIZE,IMG_SIZE))
            mask=(mask>127).astype(np.float32)
        else:
            mask=np.zeros((IMG_SIZE,IMG_SIZE))

        images.append(im)
        masks.append(mask[...,None])
        labels.append(lbs[idx])

    images=np.array(images)
    masks=np.array(masks)

    labels=tf.keras.utils.to_categorical(labels,len(cs))

    return images,masks,labels,cs,lbs

# ------------------------------------------------
# PIPELINE
# ------------------------------------------------

generate_rois()

images,masks,labels,classes,raw_labels = clf_ds()

# --------------------------
# TRAIN U-NET
# --------------------------

unet=build_unet()

unet.compile(
    optimizer="adam",
    loss=dice_loss,
    metrics=["accuracy"]
)

unet.fit(images,masks,epochs=EPOCHS_SEG,batch_size=BATCH)

unet.save("unet_model.h5")
unet.save_weights("unet_weights.h5")

# --------------------------
# CLASS WEIGHTS (Improvement)
# --------------------------

weights = compute_class_weight(
    "balanced",
    classes=np.unique(raw_labels),
    y=raw_labels
)

class_weights=dict(enumerate(weights))

# --------------------------
# TRAIN HYBRID MODEL
# --------------------------

hy,bk=build_hybrid(len(classes))

for l in bk.layers[:-30]:
    l.trainable=False

for l in bk.layers[-30:]:
    l.trainable=True

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="loss",
    patience=5,
    restore_best_weights=True
)

hy.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

hy.fit(
    [images,masks],
    labels,
    epochs=EPOCHS_CLF,
    batch_size=BATCH,
    callbacks=[early_stop],
    class_weight=class_weights
)

hy.save("hybrid_model.h5")

# ------------------------------------------------
# EVALUATION
# ------------------------------------------------

pred=hy.predict([images,masks])

yt=np.argmax(labels,axis=1)
yp=np.argmax(pred,axis=1)

cmatrix=confusion_matrix(yt,yp)

print("\nConfusion Matrix:\n")
print(pd.DataFrame(cmatrix,index=classes,columns=classes).to_string())

total_correct = np.trace(cmatrix)
total = np.sum(cmatrix)

overall_acc = total_correct / total * 100 if total>0 else 0.0

print(f"\nOverall correct: {total_correct}/{total} => Overall Accuracy: {overall_acc:.2f}%\n")

report = classification_report(yt, yp, target_names=classes, digits=4)

print("Classification Report:\n")
print(report)