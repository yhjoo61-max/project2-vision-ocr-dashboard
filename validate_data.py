import os
import pandas as pd

def validate_dataset():
    csv_path = "data/source_structured/ground_truth_multimodal_240.csv"
    report_path = "reports/data_image_validation_report.txt"
    
    # 보고서 디렉토리 생성 확인
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    
    print(f"[*] Loading CSV file from: {csv_path}")
    if not os.path.exists(csv_path):
        print(f"[ERROR] CSV file not found: {csv_path}")
        return
        
    df = pd.read_csv(csv_path)
    
    # 1. 중복 record_id 검사
    duplicate_records = df[df.duplicated(subset=['record_id'], keep=False)]
    duplicate_count = duplicate_records['record_id'].nunique()
    
    # 2. 이미지 파일 존재 여부 & 확장자 검사
    missing_images = []
    invalid_extensions = []
    valid_extensions = {'.jpg', '.jpeg', '.png'}
    
    for idx, row in df.iterrows():
        rec_id = row['record_id']
        img_path_raw = row['image_filename']
        
        # 경로 정규화 (윈도우/리눅스 호환)
        img_path = os.path.normpath(img_path_raw)
        
        # 파일 존재 검사
        if not os.path.exists(img_path):
            missing_images.append({
                "record_id": rec_id,
                "csv_path": img_path_raw,
                "normalized_path": img_path,
                "reason": "File does not exist"
            })
            
        # 확장자 검사
        _, ext = os.path.splitext(img_path.lower())
        if ext not in valid_extensions:
            invalid_extensions.append({
                "record_id": rec_id,
                "image_path": img_path_raw,
                "extension": ext if ext else "No extension",
                "reason": "Invalid image extension"
            })
            
    # 보고서 작성
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("==================================================\n")
        f.write("      DATA & IMAGE VALIDATION REPORT\n")
        f.write("==================================================\n\n")
        
        f.write(f"- Total rows in CSV: {len(df)}\n")
        f.write(f"- Unique record_ids: {df['record_id'].nunique()}\n")
        f.write(f"- Duplicate record_id count: {duplicate_count}\n")
        f.write(f"- Missing images count: {len(missing_images)}\n")
        f.write(f"- Invalid extension count: {len(invalid_extensions)}\n\n")
        
        # 1. 중복 record_id 결과 표 작성
        f.write("1. Duplicate record_ids\n")
        f.write("--------------------------------------------------\n")
        if duplicate_count > 0:
            f.write(f"{'record_id':<12} | {'document_type':<15} | {'image_filename'}\n")
            f.write("-" * 60 + "\n")
            for idx, row in duplicate_records.iterrows():
                f.write(f"{str(row['record_id']):<12} | {str(row['document_type']):<15} | {str(row['image_filename'])}\n")
        else:
            f.write("No duplicate record_ids found. [OK]\n")
        f.write("\n")
        
        # 2. 누락 이미지 결과 표 작성
        f.write("2. Missing Images\n")
        f.write("--------------------------------------------------\n")
        if len(missing_images) > 0:
            f.write(f"{'record_id':<12} | {'CSV Image Filename Path':<60} | {'Status'}\n")
            f.write("-" * 85 + "\n")
            for item in missing_images:
                f.write(f"{str(item['record_id']):<12} | {str(item['csv_path']):<60} | {item['reason']}\n")
        else:
            f.write("All referenced image files exist. [OK]\n")
        f.write("\n")
        
        # 3. 잘못된 확장자 결과 표 작성
        f.write("3. Invalid Extensions\n")
        f.write("--------------------------------------------------\n")
        if len(invalid_extensions) > 0:
            f.write(f"{'record_id':<12} | {'Image Filename Path':<60} | {'Extension'}\n")
            f.write("-" * 85 + "\n")
            for item in invalid_extensions:
                f.write(f"{str(item['record_id']):<12} | {str(item['image_path']):<60} | {item['extension']}\n")
        else:
            f.write("All images have valid extensions (.jpg, .jpeg, .png). [OK]\n")
        f.write("\n")
        
        f.write("==================================================\n")
        f.write("                  End of Report\n")
        f.write("==================================================\n")

    print(f"[+] Validation report successfully saved to: {report_path}")

    # 콘솔에도 요약 정보 출력
    print("\n--- Validation Summary ---")
    print(f"Total Rows: {len(df)}")
    print(f"Duplicates: {duplicate_count}")
    print(f"Missing Images: {len(missing_images)}")
    print(f"Invalid Extensions: {len(invalid_extensions)}")
    
    # 만약 에러가 있는 경우, 터미널에 에러 내역 표 형식 출력
    if duplicate_count > 0 or len(missing_images) > 0 or len(invalid_extensions) > 0:
        print("\n[!] WARNING: Validation detected issues!")
    else:
        print("\n[OK] Dataset and image files match 100% perfectly!")

if __name__ == "__main__":
    validate_dataset()
