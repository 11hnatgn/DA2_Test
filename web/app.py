from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import shap
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ==========================================
# 1. LOAD MÔ HÌNH MACHINE LEARNING (BLACK BOX)
# ==========================================
model_path = '../models/rf_midfielder_classifier.pkl'
rf_model = joblib.load(model_path)
explainer = shap.TreeExplainer(rf_model)
rf_classes = list(rf_model.classes_) # Thứ tự A-Z: ['Ball-Winning Mid', 'Box Crasher', 'Box-to-Box', 'Orchestrator']

# Load Database 16 Hảo thủ
df_elite = pd.read_csv('../outputs/final_ml_results_v9.csv')
elite_players = [
    'Aurélien Djani Tchouaméni', 'João Maria Lobo Alves Palhinha Gonçalves', 'Moisés Isaac Caicedo Corozo',
    'Rodrigo Hernández Cascante', 'Frenkie de Jong', 'Toni Kroos', 'Hakan Çalhanoğlu', 'Joshua Kimmich',
    'Luka Modrić', 'Bernardo Mota Veiga de Carvalho e Silva', 'Declan Rice', 'Fabián Ruiz Peña', 
    'Federico Santiago Valverde Dipetta', 'Nicolò Barella', 'Mikel Merino Zazón', 'Jude Bellingham'
]
df_elite = df_elite[df_elite['player'].isin(elite_players)].copy()

features = [
    'Passes_p90', 'Def_Actions_p90', 'Under_Pressure_p90', 
    '%_Pos_Def_Third', '%_Pos_Att_Third', '%_Prog_by_Carry', 
    '%_Pass_Long', '%_Pass_Switch', '%_Events_in_Box', 'Avg_Pass_Length'
]

feature_means = df_elite[features].mean().to_dict()

# ==========================================
# 2. KHỞI TẠO HỆ CHUYÊN GIA (WHITE BOX)
# ==========================================
scaler = MinMaxScaler()
scaler.fit(df_elite[features])

# Ma trận Trọng số của ông
archetypes_raw = pd.DataFrame({
    'Orchestrator':      [1.0, 0.4, 0.5, 0.4, 0.3, 0.3, 0.8, 0.8, 0.2, 0.8],
    'Ball-Winning Mid':  [0.6, 1.0, 0.3, 0.7, 0.1, 0.2, 0.4, 0.2, 0.0, 0.4],
    'Box-to-Box':        [0.5, 0.5, 0.5, 0.2, 0.6, 0.8, 0.2, 0.2, 0.2, 0.2],
    'Box Crasher':       [0.2, 0.4, 0.9, 0.1, 1.0, 0.7, 0.1, 0.1, 1.0, 0.1]
}, index=features).T

# ĐỒNG BỘ THỨ TỰ CLASS VỚI RANDOM FOREST ĐỂ CỘNG % KHÔNG BỊ LỆCH
archetypes = archetypes_raw.loc[rf_classes]

# ==========================================
# 3. HÀM SINH NHẬN XÉT (ĐÃ THÊM LOGIC TRIPLE HYBRID)
# ==========================================
def generate_commentary(results, missing_count):
    top1_style = results[0]['style']
    top1_prob = results[0]['confidence']
    top2_style = results[1]['style']
    top2_prob = results[1]['confidence']
    top3_style = results[2]['style']
    top3_prob = results[2]['confidence']
    
    comment = ""
    if missing_count > 0:
        comment += f"<span style='color:#ef4444'>⚠️ Lưu ý: Bạn đã bỏ trống {missing_count} thông số. Hệ thống đã tự động dùng giá trị trung bình của giải đấu để bù đắp, độ chính xác có thể bị ảnh hưởng.</span><br><br>"
        
    # TRƯỜNG HỢP 1: ALL-ROUNDER (Toàn năng / Phân bổ đều)
    if top1_prob < 40.0:
        comment += f"Mô hình AI nhận định đây là mẫu tiền vệ <b>Toàn năng (All-rounder)</b>. Các chỉ số phân bổ rất đều và không có phong cách nào vượt quá 40%. Cầu thủ này có thể làm tốt mọi nhiệm vụ trên sân từ đánh chặn, tịnh tiến đến xâm nhập, nhưng không thực sự cực đoan ở một vai trò cụ thể nào."

    # TRƯỜNG HỢP 2: PURE / DOMINANT (Thuần túy / Trội tuyệt đối)
    elif top1_prob >= 70.0 or (top1_prob >= 45.0 and top2_prob < 20.0):
        comment += f"Mô hình AI nhận định cầu thủ này mang phong cách <b>{top1_style}</b> rõ nét. "
        if top1_style == 'Orchestrator': 
            comment += "Điểm mạnh nằm ở khả năng cầm nhịp, phân phối bóng và điều tiết trận đấu từ tuyến dưới."
        elif top1_style == 'Box Crasher': 
            comment += "Rất nguy hiểm với các pha xâm nhập vòng cấm muộn và trực tiếp đe dọa khung thành đối phương."
        elif top1_style == 'Ball-Winning Mid': 
            comment += "Một cỗ máy quét thực thụ, xuất sắc trong việc giữ vị trí ở 1/3 sân nhà, thu hồi bóng và bẻ gãy các đợt tấn công."
        else: 
            comment += "Động cơ vĩnh cửu của tuyến giữa. Sở hữu khả năng lên công về thủ nhịp nhàng và tịnh tiến bóng bằng rê dắt rất tốt."
            
    # TRƯỜNG HỢP 3: TRIPLE HYBRID (Đa nhiệm - Top 2 và Top 3 đều >= 20%)
    elif top2_prob >= 20.0 and top3_prob >= 20.0:
        comment += f"Mô hình AI nhận định đây là mẫu tiền vệ đa nhiệm (Versatile Hybrid). Nền tảng lối chơi là <b>{top1_style}</b> ({top1_prob}%), nhưng cầu thủ này kết hợp xuất sắc cả phẩm chất của <b>{top2_style}</b> ({top2_prob}%) và <b>{top3_style}</b> ({top3_prob}%).<br><br>"
        comment += "💡 <b>Mẫu 'Tiền vệ hiện đại toàn diện':</b> Rất hiếm cầu thủ có thể duy trì sự cân bằng giữa 3 vai trò. Cầu thủ này mang lại giá trị chiến thuật khổng lồ, cho phép HLV chuyển đổi trạng thái đội hình mượt mà mà không cần thay người."

    # TRƯỜNG HỢP 4: TRUE HYBRID (Lai 2 phong cách)
    else:
        comment += f"Mô hình AI nhận định đây là mẫu tiền vệ lai (True Hybrid) kết hợp rõ rệt giữa <b>{top1_style}</b> ({top1_prob}%) và <b>{top2_style}</b> ({top2_prob}%).<br><br>"
        
        combo = {top1_style, top2_style}
        if combo == {'Orchestrator', 'Ball-Winning Mid'}: 
            comment += "💡 <b>Mẫu 'Số 6 toàn năng' (Complete 6):</b> Vừa đánh chặn xuất sắc ở đáy hàng tiền vệ, vừa tự mình luân chuyển và điều tiết nhịp độ trận đấu."
        elif combo == {'Orchestrator', 'Box-to-Box'}: 
            comment += "💡 <b>Mẫu 'Trạm trung chuyển di động' (Roaming Playmaker):</b> Không chỉ đứng im chia bài, cầu thủ này còn liên tục di chuyển tịnh tiến bóng, kết nối các tuyến."
        elif combo == {'Orchestrator', 'Box Crasher'}: 
            comment += "💡 <b>Mẫu 'Số 8 tấn công' (Advanced Playmaker):</b> Vừa làm nhiệm vụ kiến thiết cơ hội ở 1/3 cuối sân, vừa sẵn sàng xâm nhập dứt điểm."
        elif combo == {'Ball-Winning Mid', 'Box-to-Box'}: 
            comment += "💡 <b>Mẫu 'Động cơ đánh chặn' (Tireless Destroyer):</b> Nguồn thể lực vô tận giúp pressing và thu hồi bóng trên khắp mặt sân, sau đó lập tức kéo bóng chuyển đổi trạng thái."
        elif combo == {'Ball-Winning Mid', 'Box Crasher'}: 
            comment += "💡 <b>Mẫu 'Chó điên pressing tầm cao' (High-Pressing Finisher):</b> Dâng rất cao để pressing đoạt bóng ngay trước vòng cấm đối phương và trực tiếp dứt điểm."
        elif combo == {'Box-to-Box', 'Box Crasher'}: 
            comment += "💡 <b>Mẫu 'Tiền vệ con thoi tấn công' (Attacking Engine):</b> Lên công về thủ không biết mệt mỏi, đặc biệt nguy hiểm ở khâu đâm xuyên vào vòng cấm để ghi bàn từ tuyến hai."
            
    return comment

# ==========================================
# 4. CÁC ROUTE API
# ==========================================
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/get_elite_players', methods=['GET'])
def get_elite_players():
    players = df_elite['player'].sort_values().tolist()
    return jsonify({"success": True, "players": players})

@app.route('/get_player_data', methods=['POST'])
def get_player_data():
    player_name = request.form.get('player_name')
    player_data = df_elite[df_elite['player'] == player_name].iloc[0]
    data_dict = {f: round(player_data[f], 2) for f in features}
    return jsonify({"success": True, "data": data_dict})

@app.route('/predict_manual', methods=['POST'])
def predict_manual():
    try:
        data = request.form
        input_data = []
        missing_features = []
        
        for f in features:
            val = data.get(f, "").strip()
            if val == "":
                input_data.append(feature_means[f])
                missing_features.append(f)
            else:
                input_data.append(float(val))
                
        df_input = pd.DataFrame([input_data], columns=features)
        
        # ---------------------------------------------------------
        # KIẾN TRÚC GREY BOX (ENSEMBLE LEARNING: 60% EXPERT + 40% ML)
        # ---------------------------------------------------------
        # 1. Lấy xác suất từ Machine Learning (Random Forest)
        rf_probs = rf_model.predict_proba(df_input)[0]
        
        # 2. Lấy xác suất từ Hệ chuyên gia (Cosine Similarity)
        X_scaled = scaler.transform(df_input)
        similarities = cosine_similarity(X_scaled, archetypes)
        exp_sim = np.exp(similarities * 6.5)
        cos_probs = (exp_sim / exp_sim.sum(axis=1, keepdims=True))[0]
        
        # 3. Trộn (Blend) 2 xác suất lại với nhau (Trọng số: 60% Cosine, 40% RF)
        final_probs = (0.7 * cos_probs) + (0.3 * rf_probs)
        
        results = [{"style": rf_classes[i], "confidence": round(final_probs[i] * 100, 1)} for i in range(len(rf_classes))]
        results = sorted(results, key=lambda x: x['confidence'], reverse=True)
        
        top1_style = results[0]['style']
        top1_prob = results[0]['confidence']
        top2_style = results[1]['style']
        
        # Tính độ tin cậy của Hệ thống
        base_accuracy = 85.0
        provided_count = len(features) - len(missing_features)
        
        if len(missing_features) == 0:
            system_confidence = base_accuracy
            conf_explanation = f"Dữ liệu đầu vào đầy đủ (10/10 thông số). Độ tin cậy được bảo chứng bởi kiến trúc Grey Box (Kết hợp AI và Tri thức chuyên gia)."
        else:
            system_confidence = round(base_accuracy * (provided_count / len(features)), 1)
            missing_names = ", ".join(missing_features)
            conf_explanation = f"Bạn chỉ nhập {provided_count}/10 thông số. Thiếu: [{missing_names}]. Hệ thống phải dùng dữ liệu trung bình để bù đắp, làm giảm độ tin cậy của kết quả dự đoán."
        
        # SHAP Values (Vẫn dùng Random Forest để giải thích)
        shap_vals = explainer.shap_values(df_input)
        pred_class_idx = rf_classes.index(top1_style)
        
        if isinstance(shap_vals, np.ndarray) and len(shap_vals.shape) == 3:
            local_shap = shap_vals[0, :, pred_class_idx]
        else:
            local_shap = shap_vals[pred_class_idx][0]
            
        shap_data = [{"feature": f, "value": float(v)} for f, v in zip(features, local_shap)]
        shap_data = sorted(shap_data, key=lambda x: abs(x['value']), reverse=True)[:5]
        
        # Gọi hàm sinh nhận xét (Truyền toàn bộ mảng results vào)
        commentary = generate_commentary(results, len(missing_features))
        
        return jsonify({
            "success": True, 
            "dominant_style": top1_style, 
            "overall_confidence": system_confidence,
            "conf_explanation": conf_explanation,
            "probabilities": results, 
            "commentary": commentary,
            "shap_data": shap_data
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/predict_excel', methods=['POST'])
def predict_excel():
    try:
        if 'file' not in request.files:
            return jsonify({"success": False, "error": "Không tìm thấy file!"})
            
        file = request.files['file']
        df_raw = pd.read_excel(file)
        
        required_cols = ['Player', 'Minutes_Played', 'Total_Events', 'Passes', 'Prog_Passes', 'Prog_Carries', 
                         'Def_Actions', 'Def_Third_Events', 'Att_Third_Events', 'Long_Passes', 'Switches', 
                         'Touches_in_Box', 'Under_Pressure', 'Avg_Pass_Length']
                         
        for col in required_cols:
            if col not in df_raw.columns:
                return jsonify({"success": False, "error": f"File thiếu cột bắt buộc: {col}"})
        
        df_calc = pd.DataFrame()
        df_calc['Player'] = df_raw['Player']
        df_calc['Passes_p90'] = (df_raw['Passes'] / df_raw['Minutes_Played']) * 90
        df_calc['Def_Actions_p90'] = (df_raw['Def_Actions'] / df_raw['Minutes_Played']) * 90
        df_calc['Under_Pressure_p90'] = (df_raw['Under_Pressure'] / df_raw['Minutes_Played']) * 90
        
        df_calc['%_Pos_Def_Third'] = (df_raw['Def_Third_Events'] / df_raw['Total_Events']) * 100
        df_calc['%_Pos_Att_Third'] = (df_raw['Att_Third_Events'] / df_raw['Total_Events']) * 100
        df_calc['%_Prog_by_Carry'] = (df_raw['Prog_Carries'] / (df_raw['Prog_Carries'] + df_raw['Prog_Passes'] + 0.001)) * 100
        df_calc['%_Pass_Long'] = (df_raw['Long_Passes'] / (df_raw['Passes'] + 0.001)) * 100
        df_calc['%_Pass_Switch'] = (df_raw['Switches'] / (df_raw['Passes'] + 0.001)) * 100
        df_calc['%_Events_in_Box'] = (df_raw['Touches_in_Box'] / df_raw['Total_Events']) * 100
        df_calc['Avg_Pass_Length'] = df_raw['Avg_Pass_Length']
        
        # GREY BOX CHO EXCEL
        rf_probs = rf_model.predict_proba(df_calc[features])
        
        X_scaled = scaler.transform(df_calc[features])
        similarities = cosine_similarity(X_scaled, archetypes)
        exp_sim = np.exp(similarities * 6.5)
        cos_probs = exp_sim / exp_sim.sum(axis=1, keepdims=True)
        
        final_probs = (0.6 * cos_probs) + (0.4 * rf_probs)
        
        output_list = []
        for idx, row in df_calc.iterrows():
            player_probs = [{"style": rf_classes[i], "confidence": round(final_probs[idx][i] * 100, 1)} for i in range(4)]
            player_probs = sorted(player_probs, key=lambda x: x['confidence'], reverse=True)
            output_list.append({
                "player": row['Player'],
                "dominant": player_probs[0]['style'],
                "confidence": player_probs[0]['confidence']
            })
            
        return jsonify({"success": True, "players": output_list})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)