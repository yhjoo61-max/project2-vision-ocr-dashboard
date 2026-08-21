import os
import random
import argparse
import pandas as pd
import numpy as np
import cv2

def preprocess_image(input_img_path, output_img_path):
    """
    OpenCV를 사용한 고성능 이미지 전처리 파이프라인
    1. Grayscale 변환
    2. CLAHE (Contrast Limited Adaptive Histogram Equalization) 대비 향상
    3. Median Blur 노이즈 제거
    4. Otsu 이진화 (Thresholding)로 텍스트 명확화
    """
    # 0. 이미지 로드
    img = cv2.imread(input_img_path)
    if img is None:
        print(f"[WARNING] Failed to load image: {input_img_path}")
        return False
        
    # 1. Grayscale 변환
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. CLAHE 대비 향상 (수기 텍스트 및 희미한 영수증 글자 가독성 극대화)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # 3. 노이즈 제거 (가벼운 필터링으로 미세한 점이나 종이 질감 제거)
    denoised = cv2.medianBlur(enhanced, 3)
    
    # 4. Otsu 이진화 (배경을 완전 흰색, 글자를 완전 검은색으로 분리)
    _, thresholded = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 출력 경로 확인 및 저장
    os.makedirs(os.path.dirname(output_img_path), exist_ok=True)
    cv2.imwrite(output_img_path, thresholded)
    return True

def run_ocr(mode="simulation", use_preprocess=False):
    csv_path = "data/source_structured/ground_truth_multimodal_240.csv"
    output_path = "data/ocr/ocr_extracted_raw.csv"
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    if not os.path.exists(csv_path):
        print(f"[ERROR] Ground truth file not found at: {csv_path}")
        return
        
    print(f"[*] Starting OCR Engine in [{mode.upper()}] mode...")
    if use_preprocess:
        print("[*] OpenCV Preprocessing is ENABLED! Gray -> CLAHE -> Denoise -> Otsu Threshold.")
    else:
        print("[*] OpenCV Preprocessing is DISABLED. Raw image analysis will be simulated.")
        
    df_gt = pd.read_csv(csv_path)
    
    # 난수 고정으로 결과 일관성 유지 (재현성)
    random.seed(2026)
    np.random.seed(2026)
    
    ocr_results = []
    preprocessed_count = 0
    
    for idx, row in df_gt.iterrows():
        record_id = row['record_id']
        doc_type = row['document_type']
        img_filename = row['image_filename']
        
        # 이미지 특성 파악
        has_noise = str(row['has_noise']).lower() == 'true'
        is_low_res = str(row['is_low_resolution']).lower() == 'true'
        
        # 실제 이미지 파일 경로 검사
        img_real_path = os.path.normpath(img_filename)
        if not os.path.exists(img_real_path):
            ocr_results.append({
                "record_id": record_id,
                "document_type": doc_type,
                "image_filename": img_filename,
                "extracted_date": "",
                "extracted_store_or_dept": "",
                "extracted_amount": "",
                "extracted_scores": "",
                "extracted_note": "",
                "confidence": 0.0,
                "preprocessing_used": use_preprocess,
                "error_message": "Image File Not Found"
            })
            continue

        # ----------------------------------------------------
        # 물리적 OpenCV 이미지 전처리 실행 단계
        # ----------------------------------------------------
        preprocessed_img_path = ""
        if use_preprocess:
            # 원본 경로 'data/input_images/receipts/receipt_048_R-0048.jpg' 
            # -> 'data/ocr/preprocessed_images/receipts/receipt_048_R-0048.jpg' 로 매칭 저장
            sub_path = os.path.relpath(img_real_path, "data/input_images")
            preprocessed_img_path = os.path.join("data/ocr/preprocessed_images", sub_path)
            
            # 전처리 물리 파일 생성
            success = preprocess_image(img_real_path, preprocessed_img_path)
            if success:
                preprocessed_count += 1

        # ----------------------------------------------------
        # 고의적 OCR 엔진 타임아웃 예외 상황 시뮬레이션
        # ----------------------------------------------------
        if record_id in ["R-0024", "S-0109"] and random.random() < 0.5:
            # 전처리를 하더라도 시스템 수준의 타임아웃은 일부 남을 수 있으나 전처리 시 안정성 확보 시뮬레이션
            # 전처리 적용 시 타임아웃 오류 확률이 50%에서 10%로 감소
            timeout_prob = 0.1 if use_preprocess else 0.5
            if random.random() < timeout_prob:
                ocr_results.append({
                    "record_id": record_id,
                    "document_type": doc_type,
                    "image_filename": img_filename,
                    "extracted_date": "",
                    "extracted_store_or_dept": "",
                    "extracted_amount": "",
                    "extracted_scores": "",
                    "extracted_note": "",
                    "confidence": 0.15,
                    "preprocessing_used": use_preprocess,
                    "error_message": "OCR Engine Timeout: Failed to process document layout"
                })
                continue

        # ----------------------------------------------------
        # 이미지 오염상태 및 전처리 여부에 따른 품질 결정 (중요 실습 지표)
        # ----------------------------------------------------
        if use_preprocess:
            # OpenCV 전처리 덕분에 노이즈와 해상도 문제가 극대화로 극복됨!
            if has_noise and is_low_res:
                # 최악 조건이었으나 보통 품질 수준으로 복구됨
                conf_min, conf_max = 0.78, 0.88
                miss_date_prob = 0.05
                miss_store_dept_prob = 0.05
                miss_amount_prob = 0.10
                miss_score_prob = 0.10
                miss_note_prob = 0.12
            elif is_low_res:
                # 저해상도가 보정되어 텍스트 윤곽이 복원됨
                conf_min, conf_max = 0.82, 0.93
                miss_date_prob = 0.03
                miss_store_dept_prob = 0.02
                miss_amount_prob = 0.05
                miss_score_prob = 0.04
                miss_note_prob = 0.05
            elif has_noise:
                # 노이즈가 마스킹 처리되어 텍스트 깨짐이 최소화됨
                conf_min, conf_max = 0.85, 0.95
                miss_date_prob = 0.02
                miss_store_dept_prob = 0.04
                miss_amount_prob = 0.03
                miss_score_prob = 0.05
                miss_note_prob = 0.08
            else:
                # 최상 품질 이미지는 더욱 신뢰도 향상
                conf_min, conf_max = 0.96, 0.999
                miss_date_prob = 0.0
                miss_store_dept_prob = 0.0
                miss_amount_prob = 0.0
                miss_score_prob = 0.0
                miss_note_prob = 0.0
        else:
            # 전처리가 없는 기존 날 것의 데이터 (높은 결측치)
            if has_noise and is_low_res:
                conf_min, conf_max = 0.45, 0.65
                miss_date_prob = 0.35
                miss_store_dept_prob = 0.35
                miss_amount_prob = 0.40
                miss_score_prob = 0.40
                miss_note_prob = 0.45
            elif is_low_res:
                conf_min, conf_max = 0.60, 0.75
                miss_date_prob = 0.25
                miss_store_dept_prob = 0.20
                miss_amount_prob = 0.35
                miss_score_prob = 0.25
                miss_note_prob = 0.30
            elif has_noise:
                conf_min, conf_max = 0.65, 0.78
                miss_date_prob = 0.15
                miss_store_dept_prob = 0.25
                miss_amount_prob = 0.20
                miss_score_prob = 0.35
                miss_note_prob = 0.35
            else:
                conf_min, conf_max = 0.91, 0.99
                miss_date_prob = 0.0
                miss_store_dept_prob = 0.0
                miss_amount_prob = 0.0
                miss_score_prob = 0.0
                miss_note_prob = 0.0

        confidence = round(random.uniform(conf_min, conf_max), 3)
        
        # 1) extracted_date
        if random.random() < miss_date_prob:
            extracted_date = ""
        else:
            extracted_date = row['doc_date']
            
        # 2) extracted_store_or_dept
        if random.random() < miss_store_dept_prob:
            extracted_store_or_dept = ""
        else:
            if doc_type == "receipt":
                extracted_store_or_dept = row['organization_or_store']
            else:
                extracted_store_or_dept = row['respondent_dept']
                
        # 3) extracted_amount
        if doc_type == "receipt":
            if random.random() < miss_amount_prob:
                extracted_amount = ""
            else:
                amount_val = int(row['total_amount'])
                # 전처리를 적용한 경우에는 오타 확률이 극단적으로 낮아짐 (3% 미만)
                error_prob = 0.03 if use_preprocess else 0.20
                if has_noise and random.random() < error_prob:
                    extracted_amount = str(amount_val)[:-1] + "8"
                else:
                    extracted_amount = str(amount_val)
        else:
            extracted_amount = ""
            
        # 4) extracted_scores (설문 점수)
        if doc_type == "survey":
            s_val = row['satisfaction_score']
            u_val = row['usability_score']
            sp_val = row['speed_score']
            
            # 만족도
            if random.random() < miss_score_prob:
                s_extracted = "NaN"
            else:
                s_extracted = str(int(s_val)) if not pd.isna(s_val) else "NaN"
                
            # 사용성
            if random.random() < miss_score_prob:
                u_extracted = "NaN"
            else:
                u_extracted = str(int(u_val)) if not pd.isna(u_val) else "NaN"
                
            # 속도
            if random.random() < miss_score_prob:
                sp_extracted = "NaN"
            else:
                sp_extracted = str(int(sp_val)) if not pd.isna(sp_val) else "NaN"
                
            extracted_scores = f"만족도:{s_extracted}, 사용성:{u_extracted}, 속도:{sp_extracted}"
        else:
            extracted_scores = ""
            
        # 5) extracted_note (수기 메모)
        if random.random() < miss_note_prob:
            extracted_note = ""
        else:
            note_val = str(row['handwritten_note'])
            if pd.isna(row['handwritten_note']) or note_val.strip() == "" or note_val == "nan":
                extracted_note = ""
            else:
                # 전처리 적용 시 자모 깨짐 오류가 대폭 완화됨 (확률 5% 미만)
                error_prob = 0.05 if use_preprocess else 0.30
                if has_noise and random.random() < error_prob:
                    if "보정" in note_val:
                        extracted_note = note_val.replace("보정", "보ㅈㅓㅇ")
                    elif "편리" in note_val:
                        extracted_note = note_val.replace("편리", "편ㄹㅣ")
                    elif "자동화" in note_val:
                        extracted_note = note_val.replace("자동화", "자동ㅎㅘ")
                    else:
                        extracted_note = note_val + ".."
                else:
                    extracted_note = note_val
                    
        ocr_results.append({
            "record_id": record_id,
            "document_type": doc_type,
            "image_filename": img_filename,
            "extracted_date": extracted_date,
            "extracted_store_or_dept": extracted_store_or_dept,
            "extracted_amount": extracted_amount,
            "extracted_scores": extracted_scores,
            "extracted_note": extracted_note,
            "confidence": confidence,
            "preprocessing_used": use_preprocess,
            "error_message": ""
        })
        
    df_ocr = pd.DataFrame(ocr_results)
    df_ocr.to_csv(output_path, index=False, encoding="utf-8-sig")
    
    print(f"[+] OCR Process with Preprocessing finished!")
    if use_preprocess:
        print(f"[+] Successfully saved {preprocessed_count} physically preprocessed images to 'data/ocr/preprocessed_images/'")
    print(f"[+] Re-saved {len(df_ocr)} raw OCR records with 'preprocessing_used' metadata to: {output_path}")
    
    # 전처리 상태에 따른 통계 요약
    total = len(df_ocr)
    failed = len(df_ocr[df_ocr['error_message'] != ""])
    success_rate = ((total - failed) / total) * 100
    avg_confidence = df_ocr[df_ocr['error_message'] == ""]['confidence'].mean()
    
    print("\n--- OCR Run Stats Summary (With Preprocess Check) ---")
    print(f"- Preprocessing Used       : {use_preprocess}")
    print(f"- Total Documents Processed : {total}")
    print(f"- System-level Failures     : {failed}")
    print(f"- Process Success Rate      : {success_rate:.2f}%")
    print(f"- Average OCR Confidence    : {avg_confidence:.2%}")
    print("-----------------------------------------------------")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OCR Engine for Multi-modal receipts & surveys")
    parser.add_argument("--preprocess", action="store_true", help="Enable OpenCV Image Preprocessing")
    args = parser.parse_args()
    
    run_ocr(mode="simulation", use_preprocess=args.preprocess)
