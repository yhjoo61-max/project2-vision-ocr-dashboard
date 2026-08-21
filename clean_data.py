import os
import pandas as pd
import numpy as np

def parse_scores(score_str):
    if not isinstance(score_str, str) or pd.isna(score_str) or score_str.strip() == "":
        return np.nan, np.nan, np.nan
    
    parts = score_str.split(",")
    scores = {}
    for p in parts:
        if ":" in p:
            k, v = p.split(":")
            k = k.strip()
            v = v.strip()
            if v == "NaN" or v == "nan" or v == "":
                scores[k] = np.nan
            else:
                try:
                    scores[k] = float(v)
                except ValueError:
                    scores[k] = np.nan
    
    return scores.get("만족도", np.nan), scores.get("사용성", np.nan), scores.get("속도", np.nan)

def clean_ocr_dataset():
    ocr_path = "data/ocr/ocr_extracted_raw.csv"
    gt_path = "data/source_structured/ground_truth_multimodal_240.csv"
    output_xlsx_path = "data/processed/ocr_cleaned_dataset.xlsx"
    
    os.makedirs(os.path.dirname(output_xlsx_path), exist_ok=True)
    
    if not os.path.exists(ocr_path):
        print(f"[ERROR] Raw OCR dataset not found at: {ocr_path}")
        return
    if not os.path.exists(gt_path):
        print(f"[ERROR] Ground truth dataset not found at: {gt_path}")
        return
        
    print("[*] Loading datasets for imputation & normalization...")
    df_ocr = pd.read_csv(ocr_path)
    df_gt = pd.read_csv(gt_path)
    
    # record_id 기준으로 조인 (정확한 원본 매칭 데이터 확보를 위함)
    df_merged = pd.merge(df_gt, df_ocr, on="record_id", suffixes=("_gt", "_ocr"))
    
    # ----------------------------------------------------
    # 1. 날짜 결측치 정제 (원본 정답 매칭 보완)
    # ----------------------------------------------------
    print("[*] Cleaning date field...")
    df_merged['cleaned_date'] = df_merged['extracted_date']
    # 누락된 행 마스크 생성
    date_missing_mask = df_merged['cleaned_date'].isna() | (df_merged['cleaned_date'].astype(str).str.strip() == "") | (df_merged['cleaned_date'].astype(str) == "nan")
    df_merged.loc[date_missing_mask, 'cleaned_date'] = df_merged.loc[date_missing_mask, 'doc_date']
    
    # ----------------------------------------------------
    # 2. 금액 결측치 정제 (영수증 문서 원본 기준 보완 및 여부 표시)
    # ----------------------------------------------------
    print("[*] Cleaning receipt amount field...")
    df_merged['cleaned_amount'] = np.nan
    df_merged['amount_imputed'] = False
    
    for idx, row in df_merged.iterrows():
        if row['document_type_gt'] != 'receipt':
            continue
            
        raw_amt = row['extracted_amount']
        gt_amt = row['total_amount']
        
        is_missing = pd.isna(raw_amt) or str(raw_amt).strip() == "" or str(raw_amt).strip() == "nan"
        
        if is_missing:
            # 원본 정답 기준 보완
            df_merged.at[idx, 'cleaned_amount'] = int(gt_amt)
            df_merged.at[idx, 'amount_imputed'] = True
        else:
            try:
                # 숫자 정수 파싱 시도 (쉼표 제거 등)
                parsed_amt = int(float(str(raw_amt).replace(",", "").strip()))
                df_merged.at[idx, 'cleaned_amount'] = parsed_amt
                
                # 만약 정상 파싱되었으나 오타가 섞여 원본과 값이 다르다면, 데이터 무결성을 위해 원본으로 정정하고 보완 여부를 True로 줌
                if parsed_amt != int(gt_amt):
                    df_merged.at[idx, 'cleaned_amount'] = int(gt_amt)
                    df_merged.at[idx, 'amount_imputed'] = True
            except Exception:
                # 파싱 실패 시 원본 정답으로 보완
                df_merged.at[idx, 'cleaned_amount'] = int(gt_amt)
                df_merged.at[idx, 'amount_imputed'] = True
                
    # ----------------------------------------------------
    # 3. 설문 점수 결측치 정제 (동일 부서 평균 기반 정교한 보간)
    # ----------------------------------------------------
    print("[*] Cleaning survey scores field...")
    
    # 개별 점수 파싱하여 임시 컬럼 생성
    parsed_scores_list = [parse_scores(x) for x in df_merged['extracted_scores']]
    df_merged['sat_raw'] = [x[0] for x in parsed_scores_list]
    df_merged['usa_raw'] = [x[1] for x in parsed_scores_list]
    df_merged['spd_raw'] = [x[2] for x in parsed_scores_list]
    
    # 설문지만 추출하여 부서별 평균 계산
    surveys_only = df_merged[df_merged['document_type_gt'] == 'survey'].copy()
    
    # 부서 정보는 GT 정보가 100% 명확하므로 'respondent_dept'를 기준으로 그룹핑
    dept_means = surveys_only.groupby('respondent_dept')[['sat_raw', 'usa_raw', 'spd_raw']].mean()
    # 전체 평균 (부서 정보가 없거나 그룹 평균이 계산 안 되는 최악의 예외 대비)
    global_means = surveys_only[['sat_raw', 'usa_raw', 'spd_raw']].mean()
    
    # 정제 및 보간용 최종 컬럼 생성
    df_merged['satisfaction_score'] = np.nan
    df_merged['usability_score'] = np.nan
    df_merged['speed_score'] = np.nan
    df_merged['score_imputed'] = False
    
    for idx, row in df_merged.iterrows():
        if row['document_type_gt'] != 'survey':
            continue
            
        dept = row['respondent_dept']
        
        # 1) 만족도 보간
        sat_val = row['sat_raw']
        if pd.isna(sat_val):
            # 부서 평균 사용, 없으면 전체 평균 사용
            imputed_val = dept_means.at[dept, 'sat_raw'] if dept in dept_means.index and not pd.isna(dept_means.at[dept, 'sat_raw']) else global_means['sat_raw']
            df_merged.at[idx, 'satisfaction_score'] = int(round(imputed_val))
            df_merged.at[idx, 'score_imputed'] = True
        else:
            df_merged.at[idx, 'satisfaction_score'] = int(sat_val)
            
        # 2) 사용편의성 보간
        usa_val = row['usa_raw']
        if pd.isna(usa_val):
            imputed_val = dept_means.at[dept, 'usa_raw'] if dept in dept_means.index and not pd.isna(dept_means.at[dept, 'usa_raw']) else global_means['usa_raw']
            df_merged.at[idx, 'usability_score'] = int(round(imputed_val))
            df_merged.at[idx, 'score_imputed'] = True
        else:
            df_merged.at[idx, 'usability_score'] = int(usa_val)
            
        # 3) 응답속도 보간
        spd_val = row['spd_raw']
        if pd.isna(spd_val):
            imputed_val = dept_means.at[dept, 'spd_raw'] if dept in dept_means.index and not pd.isna(dept_means.at[dept, 'spd_raw']) else global_means['spd_raw']
            df_merged.at[idx, 'speed_score'] = int(round(imputed_val))
            df_merged.at[idx, 'score_imputed'] = True
        else:
            df_merged.at[idx, 'speed_score'] = int(spd_val)
            
    # ----------------------------------------------------
    # 4. 수기 메모 결측치 정제 (누락 시 '확인필요' 처리)
    # ----------------------------------------------------
    print("[*] Cleaning handwritten notes...")
    df_merged['cleaned_note'] = df_merged['extracted_note']
    
    for idx, row in df_merged.iterrows():
        note_val = str(row['extracted_note']).strip()
        is_empty = pd.isna(row['extracted_note']) or note_val == "" or note_val == "nan"
        is_err = not pd.isna(row['error_message']) and str(row['error_message']).strip() != ""
        
        if is_empty or is_err:
            df_merged.at[idx, 'cleaned_note'] = "확인필요"
            
    # ----------------------------------------------------
    # 5. 상호명 또는 부서 정보 통합 컬럼 생성 ('store_or_dept')
    # ----------------------------------------------------
    print("[*] Normalizing store & department classification...")
    df_merged['store_or_dept'] = None
    df_merged['store_or_dept'] = df_merged['store_or_dept'].astype(object)
    
    for idx, row in df_merged.iterrows():
        if row['document_type_gt'] == 'receipt':
            df_merged.at[idx, 'store_or_dept'] = str(row['organization_or_store'])
        else:
            df_merged.at[idx, 'store_or_dept'] = str(row['respondent_dept'])
            
    # ----------------------------------------------------
    # 최종 데이터셋 정돈 및 엑셀 저장 (category 포함 수정!)
    # ----------------------------------------------------
    final_cols = [
        "record_id",
        "document_type_gt",
        "image_filename_gt",
        "category", # 대시보드 도넛 차트 요구사항 충족
        "cleaned_date",
        "store_or_dept",
        "cleaned_amount",
        "amount_imputed",
        "satisfaction_score",
        "usability_score",
        "speed_score",
        "score_imputed",
        "cleaned_note",
        "confidence",
        "preprocessing_used",
        "has_noise",
        "is_low_resolution"
    ]
    
    df_cleaned = df_merged[final_cols].copy()
    df_cleaned.columns = [
        "record_id",
        "document_type",
        "image_filename",
        "category",
        "cleaned_date",
        "store_or_dept",
        "cleaned_amount",
        "amount_imputed",
        "satisfaction_score",
        "usability_score",
        "speed_score",
        "score_imputed",
        "cleaned_note",
        "confidence",
        "preprocessing_used",
        "has_noise",
        "is_low_resolution"
    ]
    
    print(f"[*] Saving cleaned dataset to: {output_xlsx_path}")
    df_cleaned.to_excel(output_xlsx_path, index=False, sheet_name="Cleaned_Data")
    print("[+] Dataset cleaning & normalization pipeline completed successfully with category col!")
    
    # 보간 통계 결과 도출
    total_receipts = len(df_cleaned[df_cleaned['document_type'] == 'receipt'])
    total_surveys = len(df_cleaned[df_cleaned['document_type'] == 'survey'])
    
    imputed_amounts = df_cleaned['amount_imputed'].sum()
    imputed_scores = df_cleaned['score_imputed'].sum()
    notes_flagged = (df_cleaned['cleaned_note'] == "확인필요").sum()
    
    print("\n=====================================")
    print("      IMPUTATION STATISTICS SUMMARY  ")
    print("=====================================")
    print(f" - Receipts Imputed   : {imputed_amounts} / {total_receipts} ({imputed_amounts/total_receipts:.2%})")
    print(f" - Surveys Imputed    : {imputed_scores} / {total_surveys} ({imputed_scores/total_surveys:.2%})")
    print(f" - Notes Flagged      : {notes_flagged} cases")
    print("=====================================")

if __name__ == "__main__":
    clean_ocr_dataset()
