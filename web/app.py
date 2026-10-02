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
rf_classes = list(rf_model.classes_) 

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

# TỪ ĐIỂN DỊCH THUẬT CHO GIAO DIỆN WEB
feature_dict = {
    'Passes_p90': 'Số đường chuyền mỗi 90 phút',
    'Def_Actions_p90': 'Số hành động phòng ngự mỗi 90 phút',
    'Under_Pressure_p90': 'Số pha xử lý dưới áp lực mỗi 90 phút',
    '%_Pos_Def_Third': 'Tỷ lệ hoạt động ở 1/3 sân nhà',
    '%_Pos_Att_Third': 'Tỷ lệ hoạt động ở 1/3 sân đối phương',
    '%_Prog_by_Carry': 'Tỷ lệ tịnh tiến bóng bằng rê dắt',
    '%_Pass_Long': 'Tỷ lệ chuyền dài',
    '%_Pass_Switch': 'Tỷ lệ chuyển cánh',
    '%_Events_in_Box': 'Tỷ lệ chạm bóng trong vòng cấm',
    'Avg_Pass_Length': 'Chiều dài đường chuyền trung bình'
}

# TỪ ĐIỂN GÓC NHÌN CHUYÊN GIA (BALL KNOWLEDGE)
expert_comments = {
    'Aurélien Djani Tchouaméni': "Thường được biết đến như một tiền vệ mỏ neo, mạnh ở khả năng tranh chấp, che chắn hàng phòng ngự. Tuy nhiên ở các giải đấu cấp quốc gia nơi đội tuyển Pháp rất mạnh, Tchouaméni đã có thông số kiểm soát và chuyền bóng rất ấn tượng, dẫn tới việc phong cách của anh thiên về nhóm tiền vệ cầm nhịp.",
    'João Maria Lobo Alves Palhinha Gonçalves': "Tiền vệ đánh chặn thuần tuý. Bên cạnh thông số phòng ngự ấn tượng, anh cũng có thông số chuyền bóng ổn với việc Bồ Đào Nha là một đội tuyển có hàng tiền vệ mạnh, cầm bóng nhiều ở các giải đấu lớn.",
    'Moisés Isaac Caicedo Corozo': "Ví dụ điển hình của một tiền vệ hiện đại. Dù thường được biết đến với khả năng tranh chấp, tắc bóng cũng như bao sân, Caicedo vẫn thể hiện xuất sắc khi có bóng trong chân, đặc biệt khi anh là hạt nhân trong lối chơi của đội tuyển Ecuador tại World Cup 2022.",
    'Rodrigo Hernández Cascante': "Số 6 hoàn hảo nhất thế giới hiện tại. Khả năng chia bài, chuyền bóng cũng như đánh chặn, che chắn hàng phòng ngự đã biến Rodri trở thành mảnh ghép không thể thiếu ở cả đội tuyển lẫn câu lạc bộ.",
    'Frenkie de Jong': "Thường được biến đến với phong cách cầm nhịp, rê dắt thoát pressing cũng như dải chuyền bóng ấn tượng. Tuy nhiên, tại các giải đấu lớn cấp độ đội tuyển quốc gia, thông số của de Jong lại thiên về phong cách của một tiền vệ con thoi do 2 yếu tố: phong cách đá trực diện của Hà Lan tại vòng knockout cũng như việc chính anh phải dạt cánh nhiều hơn để phục vụ việc lên bóng của đội.",
    'Toni Kroos': "Ví dụ rõ ràng nhất của một tiền vệ cầm nhịp. Toni Kroos luôn chứng minh mình là một trong những chân chuyền xuất sắc nhất thế giới, bên cạnh đó các thông số về phòng ngự cũng như xâm nhập vòng cấm không quá cao cũng góp phần khiến phong cách của anh thiên hẳn về nhóm cầm nhịp.",
    'Hakan Çalhanoğlu': "Từ một tiền vệ tấn công, tiền đạo cánh tiến hoá thành tiền vệ trung tâm, điểm mạnh của Çalhanoğlu chính là kỹ năng chuyền bóng xuất sắc, góp phần giúp anh trở thành một tiền vệ cầm nhịp hàng đầu thế giới.",
    'Joshua Kimmich': "Dù thường được biết đến như một trong những tiền vệ cầm nhịp hàng đầu thế giới, việc phải thi đấu khá nhiều ở vị trí hậu vệ cánh phải trong các giải đấu cấp độ đội tuyển đã khiến thông số của Kimmich thiên về phong cách tiền vệ con thoi, xâm nhập vòng cấm.",
    'Luka Modrić': "Một trong những tiền vệ hiếm hoi trong lịch sử bóng đá có thể thi đấu ở đẳng cấp cao nhất ở cả vai trò công nhân (tiền vệ con thoi) lẫn nghệ sĩ (tiền vệ cầm nhịp). Thông số của Luka Modrić cũng thể hiện rõ điều này khi phong cách thi đấu của anh khá cân bằng giữa 2 phong cách trên.",
    'Bernardo Mota Veiga de Carvalho e Silva': "Bernardo Silva được biết đến là một tiền vệ có khả năng kéo bóng, chuyền bóng cũng như vùng hoạt động rất rộng. Tuy nhiên ở các giải đấu lớn cấp độ đội tuyển, việc thường được xếp khi đấu ở hàng công (tiền đạo cánh phải) đã khiến thông số về chuyền bóng, cầm nhịp của anh bị ảnh hưởng đáng kể.",
    'Declan Rice': "Một trong những tiền vệ xuất sắc và toàn diện nhất bóng đá đương đại. Ở các giải đấu cấp độ đội tuyển, việc phải thi đấu ở vị trí mỏ neo hàng tiền vệ trong nhiều trận đấu đã khiến thông số xâm nhập vòng cấm của Declan Rice thấp hơn khá nhiều so với ở câu lạc bộ.",
    'Fabián Ruiz Peña': "Một trong những tiền vệ con thoi toàn diện nhất bóng đá hiện tại. Không chỉ có vùng hoạt động rộng, Fabián Ruiz còn rất mạnh ở khả năng xâm nhập vòng cấm cũng như xử lý bóng trong không gian hẹp.",
    'Federico Santiago Valverde Dipetta': "Valverde thường được biết đến như một trong những tiền vệ con thoi hàng đầu thế giới. Tuy nhiên ở các giải đấu cấp độ đội tuyển, việc trở thành hạt nhân tuyến giữa của đội tuyển Uruguay đã giúp thông số cầm bóng, chuyền bóng của anh tăng lên đáng kể, khiến phong cách của anh lệch mạnh về nhóm tiền vệ cầm nhịp.",
    'Nicolò Barella': "Sở hữu nguồn năng lượng vô hạn, kết hợp với việc được thi đấu đúng như ở câu lạc bộ, thông số của Barella đã thể hiện rõ anh là một tiền vệ con thoi với khả năng xâm nhập rất đáng gờm.",
    'Mikel Merino Zazón': "Mikel Merino được biết đến là một trong những tiền vệ có khả năng xâm nhập vòng cấm xuất sắc nhất thế giới. Thông số của anh cũng thể hiện điều đó với tỷ lệ xâm nhập vòng cấm rất cao, cũng như khả năng bao sân vốn có của một tiền vệ con thoi.",
    'Jude Bellingham': "Một trong những tiền vệ có khả năng ghi bàn, đóng góp vào tấn công xuất sắc nhất bóng đá hiện đại. Dù thi đấu ở nhiều vị trí khác nhau trong hàng tiền vệ đội tuyển Anh, thông số của Bellingham vẫn thể hiện rõ việc anh là một tiền vệ con thoi với khả năng xâm nhập vòng cấm xuất sắc."
}

# ==========================================
# 2. KHỞI TẠO HỆ CHUYÊN GIA (WHITE BOX)
# ==========================================
scaler = MinMaxScaler()
scaler.fit(df_elite[features])

archetypes_raw = pd.DataFrame({
    'Orchestrator':      [1.0, 0.4, 0.5, 0.4, 0.3, 0.3, 0.8, 0.8, 0.2, 0.8],
    'Ball-Winning Mid':  [0.4, 1.0, 0.3, 0.7, 0.1, 0.2, 0.4, 0.2, 0.0, 0.4],
    'Box-to-Box':        [0.5, 0.5, 0.5, 0.2, 0.6, 0.8, 0.2, 0.2, 0.2, 0.2],
    'Box Crasher':       [0.2, 0.4, 0.9, 0.1, 1.0, 0.7, 0.1, 0.0, 1.0, 0.1]
}, index=features).T

archetypes = archetypes_raw.loc[rf_classes]

# ==========================================
# 3. HÀM SINH NHẬN XÉT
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
        
    if top1_prob < 40.0:
        comment += f"Mô hình AI nhận định đây là mẫu tiền vệ <b>Toàn năng (All-rounder)</b>. Các chỉ số phân bổ rất đều và không có phong cách nào vượt quá 40%. Cầu thủ này có thể làm tốt mọi nhiệm vụ trên sân từ đánh chặn, tịnh tiến đến xâm nhập, nhưng không thực sự cực đoan ở một vai trò cụ thể nào."
    elif top1_prob >= 75.0 or (top1_prob >= 45.0 and top2_prob < 20.0):
        comment += f"Mô hình AI nhận định cầu thủ này mang phong cách <b>{top1_style}</b> rõ nét. "
        if top1_style == 'Orchestrator': comment += "Điểm mạnh nằm ở khả năng cầm nhịp, phân phối bóng và điều tiết trận đấu từ tuyến dưới."
        elif top1_style == 'Box Crasher': comment += "Rất nguy hiểm với các pha xâm nhập vòng cấm muộn và trực tiếp đe dọa khung thành đối phương."
        elif top1_style == 'Ball-Winning Mid': comment += "Một cỗ máy quét thực thụ, xuất sắc trong việc giữ vị trí ở 1/3 sân nhà, thu hồi bóng và bẻ gãy các đợt tấn công."
        else: comment += "Động cơ vĩnh cửu của tuyến giữa. Sở hữu khả năng lên công về thủ nhịp nhàng và tịnh tiến bóng bằng rê dắt rất tốt."
    elif top2_prob >= 20.0 and top3_prob >= 20.0:
        comment += f"Mô hình AI nhận định đây là mẫu tiền vệ đa nhiệm (Versatile Hybrid). Nền tảng lối chơi là <b>{top1_style}</b> ({top1_prob}%), nhưng cầu thủ này kết hợp xuất sắc cả phẩm chất của <b>{top2_style}</b> ({top2_prob}%) và <b>{top3_style}</b> ({top3_prob}%).<br><br>"
        comment += "💡 <b>Mẫu 'Tiền vệ hiện đại toàn diện':</b> Rất hiếm cầu thủ có thể duy trì sự cân bằng giữa 3 vai trò. Cầu thủ này mang lại giá trị chiến thuật khổng lồ, cho phép HLV chuyển đổi trạng thái đội hình mượt mà mà không cần thay người."
    else:
        comment += f"Mô hình AI nhận định đây là mẫu tiền vệ lai (True Hybrid) kết hợp rõ rệt giữa <b>{top1_style}</b> ({top1_prob}%) và <b>{top2_style}</b> ({top2_prob}%).<br><br>"
        combo = {top1_style, top2_style}
        if combo == {'Orchestrator', 'Ball-Winning Mid'}: comment += "💡 <b>Mẫu 'Số 6 toàn năng' (Complete 6):</b> Vừa đánh chặn xuất sắc ở đáy hàng tiền vệ, vừa tự mình luân chuyển và điều tiết nhịp độ trận đấu."
        elif combo == {'Orchestrator', 'Box-to-Box'}: comment += "💡 <b>Mẫu 'Trạm trung chuyển di động' (Roaming Playmaker):</b> Không chỉ đứng im chia bài, cầu thủ này còn liên tục di chuyển tịnh tiến bóng, kết nối các tuyến."
        elif combo == {'Orchestrator', 'Box Crasher'}: comment += "💡 <b>Mẫu 'Số 8 tấn công' (Advanced Playmaker):</b> Vừa làm nhiệm vụ kiến thiết cơ hội ở 1/3 cuối sân, vừa sẵn sàng xâm nhập dứt điểm."
        elif combo == {'Ball-Winning Mid', 'Box-to-Box'}: comment += "💡 <b>Mẫu 'Động cơ đánh chặn' (Tireless Destroyer):</b> Nguồn thể lực vô tận giúp pressing và thu hồi bóng trên khắp mặt sân, sau đó lập tức kéo bóng chuyển đổi trạng thái."
        elif combo == {'Ball-Winning Mid', 'Box Crasher'}: comment += "💡 <b>Mẫu 'Chó điên pressing tầm cao' (High-Pressing Finisher):</b> Dâng rất cao để pressing đoạt bóng ngay trước vòng cấm đối phương và trực tiếp dứt điểm."
        elif combo == {'Box-to-Box', 'Box Crasher'}: comment += "💡 <b>Mẫu 'Tiền vệ con thoi tấn công' (Attacking Engine):</b> Lên công về thủ không biết mệt mỏi, đặc biệt nguy hiểm ở khâu đâm xuyên vào vòng cấm để ghi bàn từ tuyến hai."
    return comment

def get_shap_explanation(feature_raw, shap_val, input_val, mean_val, dominant_style):
    feat_name = feature_dict.get(feature_raw, feature_raw)
    if input_val > mean_val * 1.15: trend = "cao hơn mức trung bình"
    elif input_val < mean_val * 0.85: trend = "thấp hơn mức trung bình"
    else: trend = "ở mức trung bình"
        
    if shap_val > 0:
        return f"[{feat_name}] đang {trend}. Đặc điểm này tương đồng với nguyên mẫu chiến thuật, đóng góp tích cực (+{shap_val:.2f}) vào việc phân loại cầu thủ vào nhóm {dominant_style}."
    else:
        return f"[{feat_name}] đang {trend}. Đặc điểm này có xu hướng đi ngược lại với nguyên mẫu {dominant_style}, tạo ra tác động giảm trừ xác suất ({shap_val:.2f}), tuy nhiên tổng thể vẫn được bù đắp bởi các chỉ số khác."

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
        elite_name = data.get('elite_name', '') # Lấy tên cầu thủ mẫu nếu có
        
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
        
        rf_probs = rf_model.predict_proba(df_input)[0]
        X_scaled = scaler.transform(df_input)
        similarities = cosine_similarity(X_scaled, archetypes)
        exp_sim = np.exp(similarities * 6.5)
        cos_probs = (exp_sim / exp_sim.sum(axis=1, keepdims=True))[0]
        
        final_probs = (0.7 * cos_probs) + (0.3 * rf_probs)
        
        results = [{"style": rf_classes[i], "confidence": round(final_probs[i] * 100, 1)} for i in range(len(rf_classes))]
        results = sorted(results, key=lambda x: x['confidence'], reverse=True)
        
        top1_style = results[0]['style']
        
        base_accuracy = 85.0
        provided_count = len(features) - len(missing_features)
        if len(missing_features) == 0:
            system_confidence = base_accuracy
            conf_explanation = f"Dữ liệu đầu vào đầy đủ (10/10 thông số). Độ tin cậy được tính toán dựa trên kiến trúc Grey Box (Kết hợp AI và Tri thức chuyên gia)."
        else:
            system_confidence = round(base_accuracy * (provided_count / len(features)), 1)
            missing_names = ", ".join(missing_features)
            conf_explanation = f"Bạn chỉ nhập {provided_count}/10 thông số. Thiếu: [{missing_names}]. Hệ thống phải dùng dữ liệu trung bình để bù đắp, làm giảm độ tin cậy của kết quả dự đoán."
        
        shap_vals = explainer.shap_values(df_input)
        pred_class_idx = rf_classes.index(top1_style)
        
        if isinstance(shap_vals, np.ndarray) and len(shap_vals.shape) == 3:
            local_shap = shap_vals[0, :, pred_class_idx]
        else:
            local_shap = shap_vals[pred_class_idx][0]
            
        shap_data = []
        for f, v in zip(features, local_shap):
            val = float(v)
            input_val = float(df_input[f].iloc[0])
            mean_val = feature_means[f]
            desc = get_shap_explanation(f, val, input_val, mean_val, top1_style)
            shap_data.append({"feature_raw": f, "feature_vi": feature_dict[f], "value": val, "desc": desc})
            
        shap_data = sorted(shap_data, key=lambda x: abs(x['value']), reverse=True)[:5]
        commentary = generate_commentary(results, len(missing_features))
        
        # Lấy nhận xét chuyên gia nếu là cầu thủ mẫu
        expert_comment = expert_comments.get(elite_name, "")
        
        return jsonify({
            "success": True, 
            "dominant_style": top1_style, 
            "overall_confidence": system_confidence,
            "conf_explanation": conf_explanation,
            "probabilities": results, 
            "commentary": commentary,
            "shap_data": shap_data,
            "expert_comment": expert_comment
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
        
        rf_probs = rf_model.predict_proba(df_calc[features])
        X_scaled = scaler.transform(df_calc[features])
        similarities = cosine_similarity(X_scaled, archetypes)
        exp_sim = np.exp(similarities * 6.5)
        cos_probs = exp_sim / exp_sim.sum(axis=1, keepdims=True)
        
        final_probs = (0.7 * cos_probs) + (0.3 * rf_probs)
        
        all_shap_vals = explainer.shap_values(df_calc[features])
        
        output_list = []
        for idx, row in df_calc.iterrows():
            player_probs = [{"style": rf_classes[i], "confidence": round(final_probs[idx][i] * 100, 1)} for i in range(4)]
            player_probs = sorted(player_probs, key=lambda x: x['confidence'], reverse=True)
            
            top1_style = player_probs[0]['style']
            top1_prob = player_probs[0]['confidence']
            
            pred_class_idx = rf_classes.index(top1_style)
            if isinstance(all_shap_vals, np.ndarray) and len(all_shap_vals.shape) == 3:
                local_shap = all_shap_vals[idx, :, pred_class_idx]
            else:
                local_shap = all_shap_vals[pred_class_idx][idx]
                
            shap_data = []
            for f, v in zip(features, local_shap):
                val = float(v)
                input_val = float(df_calc.iloc[idx][f])
                mean_val = feature_means[f]
                desc = get_shap_explanation(f, val, input_val, mean_val, top1_style)
                shap_data.append({"feature_raw": f, "feature_vi": feature_dict[f], "value": val, "desc": desc})
                
            shap_data = sorted(shap_data, key=lambda x: abs(x['value']), reverse=True)[:5]
            commentary = generate_commentary(player_probs, 0)
            
            output_list.append({
                "player": row['Player'],
                "dominant": top1_style,
                "confidence": top1_prob,
                "probabilities": player_probs,
                "commentary": commentary,
                "shap_data": shap_data
            })
            
        return jsonify({"success": True, "players": output_list})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)