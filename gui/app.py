from pathlib import Path
import re
import string
from functools import lru_cache
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv, rgb2lab
from skimage.feature import hog

ROOT = Path(__file__).resolve().parent

@lru_cache(maxsize=None)
def load(name):
    return joblib.load(ROOT / name)

NUM_MODELS = {'Linear Regression':'linear_regression.pkl', 'KNN':'knn_regressor.pkl', 'From Scratch':'linear_scratch.pkl', 'Voting Regressor':'voting_regressor.pkl'}
IMAGE_MODELS = {'Logistic Regression':('pca_v10','lr_v10'), 'KNN':('pca_knn10','knn_v10'), 'K-Means':('pca_km10','kmeans_v10')}

def numerical_predict(values, names):
    x = load('preprocessor.pkl').transform(pd.DataFrame([values]))
    return {name:float(load(NUM_MODELS[name]).predict(x)[0]) for name in names}

def image_features(image):
    img = np.array(image.convert('RGB').resize((128,128)), dtype=np.float32)/255.0
    h = hog(rgb2gray(img), orientations=9, pixels_per_cell=(16,16), cells_per_block=(2,2))
    hsv, lab = rgb2hsv(img), rgb2lab(img)
    feats = []
    for y0,y1,x0,x1 in [(0,128,0,128),(32,96,32,96),(0,64,0,64),(0,64,64,128),(64,128,0,64),(64,128,64,128)]:
        a,b = hsv[y0:y1,x0:x1], lab[y0:y1,x0:x1]
        joint,_,_ = np.histogram2d(a[...,0].ravel(),a[...,1].ravel(),bins=(18,8),range=((0,1),(0,1)))
        joint = joint.ravel()
        feats.extend(np.sqrt(joint/max(joint.sum(),1)))
        for c,(lo,hi) in enumerate([(0,100),(-128,128),(-128,128)]):
            hist,_ = np.histogram(b[...,c],bins=16,range=(lo,hi))
            feats.extend(np.sqrt(hist/max(hist.sum(),1)))
    return np.hstack([h,np.array(feats,dtype=np.float32)]).reshape(1,-1)

def image_predict(image,names):
    x = load('models/scaler_v10.joblib').transform(image_features(image))
    results = {}
    for name in names:
        pca,model = IMAGE_MODELS[name]
        v = load(f'models/{pca}.joblib').transform(x)
        label = load(f'models/{model}.joblib').predict(v)[0]
        if name == 'K-Means':
            label = load('models/kmeans_v10_mapping.joblib')[label]
        results[name] = str(load('models/label_encoder.joblib').inverse_transform([label])[0])
    return results

def clean_sms(text):
    text = re.sub(r'<[^>]*>', ' ', text.lower())
    return ' '.join(re.sub(r'[^a-z0-9$£€%\s]', ' ', text).split())

def normalize_arabic(text):
    text = re.sub(r'<.*?>',' ',str(text).lower())
    text = re.sub(r'[\u064B-\u065F\u0670]','',text).replace('ـ','')
    text = re.sub('[إأآا]','ا',text).replace('ى','ي')
    text = text.translate(str.maketrans(string.punctuation,' '*len(string.punctuation)))
    text = re.sub(r'[،؛؟«»…]',' ',text)
    text = re.sub(r'\d',' ',text)
    return re.sub(r'\s+',' ',text).strip()

def text_predict(text,arabic=False):
    if arabic:
        bundle = load('best_model.pkl')
        cleaned = ' '.join(w for w in normalize_arabic(text).split() if w not in bundle['stopwords'])
        model = bundle['pipeline']
    else:
        cleaned = clean_sms(text)
        model = load('models/best_spam_pipeline.pkl')
    if not cleaned:
        raise ValueError('Please enter text that is not empty after cleaning.')
    return str(model.predict([cleaned])[0]), type(model.steps[-1][1]).__name__

def main():
    import streamlit as st
    st.set_page_config(page_title='Machine Learning Project',page_icon='🧠',layout='wide')
    st.title('Machine Learning Project')
    st.caption('Saved models • Prediction only • No retraining')
    a,b,c,d = st.tabs(['Part A · Insurance','Part B · Flowers','Part C · SMS Spam','Bonus · Arabic News'])
    with a:
        st.header('Medical Insurance Cost')
        with st.form('insurance'):
            left,right=st.columns(2)
            with left:
                age=st.number_input('Age',18,100,30)
                bmi=st.number_input('BMI',min_value=1.0,max_value=100.0,value=25.0)
                children=st.number_input('Children',0,20,0)
            with right:
                sex=st.selectbox('Sex',['male','female'])
                smoker=st.selectbox('Smoker',['no','yes'])
                region=st.selectbox('Region',['southwest','southeast','northwest','northeast'])
            names=st.multiselect('Models',list(NUM_MODELS),default=list(NUM_MODELS))
            if st.form_submit_button('Predict insurance cost'):
                try:
                    if not names: raise ValueError('Select at least one model.')
                    result=numerical_predict(dict(age=age,bmi=bmi,children=children,sex=sex,smoker=smoker,region=region),names)
                    st.table(pd.DataFrame([{'Model':k,'Predicted charges':f'{v:,.2f}'} for k,v in result.items()]))
                except Exception as e: st.error(str(e))
    with b:
        st.header('Flowers Recognition')
        file=st.file_uploader('Upload a flower image',type=['jpg','jpeg','png','webp'])
        names=st.multiselect('Image models',list(IMAGE_MODELS),default=list(IMAGE_MODELS))
        if file is not None:
            try:
                image=Image.open(file).convert('RGB')
                st.image(image,width=300)
                if st.button('Classify flower'):
                    if not names: raise ValueError('Select at least one model.')
                    st.table(pd.DataFrame([{'Model':k,'Flower':v} for k,v in image_predict(image,names).items()]))
            except Exception as e: st.error(str(e))
    with c:
        st.header('SMS Spam Detection')
        message=st.text_area('Enter SMS message',key='sms')
        if st.button('Check message'):
            try:
                label,model=text_predict(message)
                (st.error if label=='spam' else st.success)(label.upper())
                st.caption(f'Model: {model}')
            except Exception as e: st.error(str(e))
    with d:
        st.header('Arabic News Classification')
        article=st.text_area('اكتب المقال باللغة العربية',key='arabic',height=180)
        if st.button('Classify article'):
            try:
                label,model=text_predict(article,True)
                st.success(label)
                st.caption(f'Model: {model}')
            except Exception as e: st.error(str(e))

if __name__=='__main__':
    main()
