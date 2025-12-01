import torch
import numpy as np
import os
import pickle
import json
import pandas as pd
import ast

from model import NeuMF

# ==========================================
# 1. 설정
# ==========================================
DATA_DIR = 'data/'
EMBED_DIM = 64
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHECKPOINT_PATH = 'checkpoint_epoch_15.pth' # ★ 가장 성능 좋았던 모델 파일명으로 수정!

def load_meta_data():
    print("📚 메타 데이터 로딩 중...")
    
    # 1. ID Maps (숫자 -> 원래 ID 복원용은 아니고 개수 파악용)
    with open(os.path.join(DATA_DIR, 'id_maps.pkl'), 'rb') as f:
        maps = pickle.load(f)
    
    # 2. Song Meta (ID -> 노래 제목/가수 변환용)
    # Colab에서 다운받은 song_meta.json이 data 폴더나 루트에 있어야 합니다.
    # 만약 없다면 이 부분은 스킵하고 ID만 출력해야 합니다.
    song_meta_path = 'song_meta.json' # 경로 확인!
    if not os.path.exists(song_meta_path):
        song_meta_path = os.path.join(DATA_DIR, 'song_meta.json')
    
    id_to_info = {}
    if os.path.exists(song_meta_path):
        with open(song_meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
            # song_id_map을 뒤집어서 (Encoded ID -> Raw ID)를 찾아야 함
            raw_to_encoded = maps['song']
            encoded_to_raw = {v: k for k, v in raw_to_encoded.items()}
            
            # Raw ID로 제목 찾기 위한 딕셔너리
            raw_id_to_title = {m['id']: f"{m['song_name']} - {m['artist_name_basket'][0] if m['artist_name_basket'] else 'Unknown'}" for m in meta}
            
            # Final Map: Encoded ID -> Title
            for enc_id, raw_id in encoded_to_raw.items():
                if raw_id in raw_id_to_title:
                    id_to_info[enc_id] = raw_id_to_title[raw_id]
                else:
                    id_to_info[enc_id] = f"Unknown Song (ID: {raw_id})"
    else:
        print("⚠️ song_meta.json을 찾을 수 없습니다. 노래 제목 대신 ID만 출력합니다.")
    
    return maps, id_to_info

def inference():
    # 1. 메타 데이터 및 모델 준비
    maps, id_to_title = load_meta_data()
    
    num_songs = len(maps['song']) 
    num_tags = len(maps['tag']) + 1
    num_artists = len(maps['artist']) + 1
    num_genres = len(maps['genre']) + 1
    
    print("🤖 모델 로딩 중...")
    model = NeuMF(num_songs, num_tags, num_artists, num_genres, EMBED_DIM, pretrained_weights=None)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    
    # 2. 검증 데이터에서 샘플 유저 가져오기
    val_df = pd.read_json(os.path.join(DATA_DIR, 'val_data.json'), orient='records')
    
    # 문자열 파싱
    for col in ['songs', 'answers', 'tags', 'artists', 'genres']:
        if isinstance(val_df[col].iloc[0], str):
            val_df[col] = val_df[col].apply(ast.literal_eval)

    # 랜덤하게 3명 뽑아서 추천해보기
    sample_users = val_df.sample(3)
    
    print("\n" + "="*50)
    print("🎧 AI DJ의 추천 결과 미리보기")
    print("="*50)

    with torch.no_grad():
        for idx, row in sample_users.iterrows():
            history = row['songs']
            answers = row['answers']
            tags = row['tags']
            artists = row['artists']
            genres = row['genres']
            
            # 텐서 변환 (Batch Size = 1)
            hist_tensor = torch.tensor([history], dtype=torch.long).to(DEVICE)
            tags_tensor = torch.tensor([tags], dtype=torch.long).to(DEVICE)
            arts_tensor = torch.tensor([artists], dtype=torch.long).to(DEVICE)
            gens_tensor = torch.tensor([genres], dtype=torch.long).to(DEVICE)
            
            # --- 후보군 생성 (정답 + 랜덤 오답 99개) ---
            # 실제 서비스라면 전체 곡을 대상으로 하겠지만, 여기선 성능 검증용 방식 그대로 1 vs 100
            candidates = answers[:1] # 정답 1개
            while len(candidates) < 100:
                neg = np.random.randint(0, num_songs)
                if neg not in history and neg not in candidates:
                    candidates.append(neg)
            
            cand_tensor = torch.tensor(candidates, dtype=torch.long).to(DEVICE)
            
            # --- 모델 예측 ---
            # Expansion
            hist_exp = hist_tensor.repeat(100, 1)
            tags_exp = tags_tensor.repeat(100, 1)
            arts_exp = arts_tensor.repeat(100, 1)
            gens_exp = gens_tensor.repeat(100, 1)
            
            scores = model(hist_exp, tags_exp, arts_exp, gens_exp, cand_tensor)
            
            # Top-5 추출
            _, topk_indices = torch.topk(scores, k=5)
            topk_indices = topk_indices.cpu().numpy()
            
            # --- 결과 출력 ---
            print(f"\n👤 User #{idx}")
            
            # History 출력 (최대 3개만)
            hist_titles = [id_to_title.get(s, f"ID:{s}") for s in history[:3]]
            print(f"   📜 History (Recent 3): {hist_titles} ... (Total {len(history)} songs)")
            
            # 정답 출력
            ans_title = id_to_title.get(answers[0], f"ID:{answers[0]}") if answers else "None"
            print(f"   🎯 Hidden Truth: {ans_title}")
            
            print(f"   🤖 AI Top-5 Recommendations:")
            for i, rank_idx in enumerate(topk_indices):
                song_id = candidates[rank_idx]
                title = id_to_title.get(song_id, f"Song ID {song_id}")
                is_correct = "✅ Correct!" if song_id in answers else ""
                print(f"      {i+1}. {title} {is_correct}")

if __name__ == '__main__':
    inference()