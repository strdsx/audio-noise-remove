import streamlit as st
from moviepy import VideoFileClip, AudioFileClip
import scipy.io.wavfile as wav
import noisereduce as nr
import numpy as np
import os
import tempfile
from pathlib import Path
import gc

# --- Streamlit 페이지 설정 ---
st.set_page_config(
    page_title="노이즈 제거기", 
    page_icon="🔊",
    initial_sidebar_state="collapsed"
)

st.title("🔊 오디오/동영상 노이즈 제거기")
st.markdown("""
오디오 또는 동영상 파일을 업로드하면 배경 소음을 자동으로 줄여줍니다.
- **처리 시간**: 파일 길이에 따라 1~3분 정도 소요될 수 있습니다.
- **주의**: 완벽하게 제거되지 않을 수 있으며, 약간의 왜곡이 발생할 수 있습니다.
- **출력 포맷**: MP3 오디오 파일로 다운로드됩니다.
""")

st.info("💡 **팁**: 처리 중 메모리 부족 에러가 발생하면 파일을 짧게 편집하여 다시 시도해주세요.")

# --- 파일 업로더 ---
uploaded_file = st.file_uploader(
    "파일을 업로드하세요", 
    type=['mp4', 'mov', 'avi', 'mkv', 'wav', 'mp3', 'm4a', 'flac']
)

if uploaded_file is not None:
    # 파일 정보 추출
    file_name = uploaded_file.name
    file_extension = Path(file_name).suffix.lower()
    is_video = file_extension in ['.mp4', '.mov', '.avi', '.mkv']
    
    # 파일 크기 표시
    file_size_mb = uploaded_file.size / (1024 * 1024)
    st.info(f"📁 파일: {file_name} ({file_size_mb:.1f}MB)")

    if st.button('🎵 노이즈 제거 시작하기', type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # 모든 임시 파일 경로를 추적
        input_path = None
        original_audio_path = None
        reduced_audio_path = None
        output_path = None
        video = None
        audio = None
        
        try:
            # --- 0. 입력 파일 저장 ---
            status_text.text("0/4 파일 준비 중...")
            progress_bar.progress(10)
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tfile:
                tfile.write(uploaded_file.getvalue())
                input_path = tfile.name
            
            # --- 1. 오디오 추출 ---
            status_text.text("1/4 오디오 추출 중...")
            progress_bar.progress(25)
            
            # NamedTemporaryFile 사용으로 변경 (mktemp 대신)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                original_audio_path = tmp.name
            
            if is_video:
                # 동영상에서 오디오 추출
                video = VideoFileClip(input_path)
                if video.audio is None:
                    st.error("❌ 동영상에 오디오 트랙이 없습니다.")
                    raise Exception("오디오 트랙 없음")
                video.audio.write_audiofile(
                    original_audio_path, 
                    logger=None,
                    bitrate="128k"  # 메모리 절약을 위한 비트레이트 제한
                )
                video.close()
                video = None
                gc.collect()  # 메모리 즉시 해제
            else:
                # 오디오 파일을 WAV로 변환
                audio = AudioFileClip(input_path)
                audio.write_audiofile(
                    original_audio_path, 
                    logger=None,
                    bitrate="128k"
                )
                audio.close()
                audio = None
                gc.collect()

            # --- 2. 노이즈 제거 수행 ---
            status_text.text("2/4 노이즈 분석 및 제거 중... (시간이 걸릴 수 있습니다)")
            progress_bar.progress(50)
            
            rate, data = wav.read(original_audio_path)
            
            # 메모리 효율을 위해 스테레오를 모노로 변환
            if data.ndim > 1:
                # 스테레오를 모노로 변환 (메모리 절약)
                data = np.mean(data, axis=1).astype(np.float32)
            else:
                data = data.astype(np.float32)
            
            # 노이즈 제거 (메모리 효율적인 파라미터 사용)
            reduced_noise_data = nr.reduce_noise(
                y=data, 
                sr=rate,
                stationary=True,  # 메모리 효율적인 옵션
                prop_decrease=0.8  # 노이즈 제거 강도 조절
            )
            
            # 메모리 해제
            del data
            gc.collect()

            # --- 3. 처리된 오디오 저장 ---
            status_text.text("3/4 오디오 파일 저장 중...")
            progress_bar.progress(75)
            
            # NamedTemporaryFile 사용으로 변경
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                reduced_audio_path = tmp.name
            wav.write(reduced_audio_path, rate, reduced_noise_data.astype(np.int16))
            
            # 메모리 해제
            del reduced_noise_data
            gc.collect()

            # --- 4. MP3로 변환 ---
            status_text.text("4/4 MP3로 변환 중...")
            progress_bar.progress(90)
            
            # NamedTemporaryFile 사용으로 변경
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                output_path = tmp.name
            audio = AudioFileClip(reduced_audio_path)
            audio.write_audiofile(
                output_path, 
                logger=None,
                bitrate="128k"  # 파일 크기 최적화
            )
            audio.close()
            audio = None
            gc.collect()

            # --- 5. 결과 출력 ---
            progress_bar.progress(100)
            status_text.text("✅ 완료!")
            st.success('🎉 노이즈 제거가 완료되었습니다!')
            
            st.subheader("결과 비교")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**원본 오디오**")
                st.audio(original_audio_path)

            with col2:
                st.markdown("**노이즈 제거된 오디오**")
                st.audio(output_path)
            
            # --- 6. 다운로드 버튼 제공 ---
            with open(output_path, "rb") as file:
                file_data = file.read()
                base_name = Path(file_name).stem
                output_filename = f"noise_reduced_{base_name}.mp3"
                
                st.download_button(
                    label="📥 결과 오디오 파일 다운로드 (MP3)",
                    data=file_data,
                    file_name=output_filename,
                    mime="audio/mpeg",
                    type="primary"
                )
        
        except MemoryError:
            st.error("❌ 메모리 부족 오류가 발생했습니다. 파일이 너무 큽니다. 더 짧은 파일로 시도해주세요.")
        except Exception as e:
            st.error(f"❌ 오류가 발생했습니다: {str(e)}")
            with st.expander("상세 오류 정보"):
                import traceback
                st.code(traceback.format_exc())
        
        finally:
            # --- 리소스 정리 (반드시 실행) ---
            
            # 1. moviepy 객체 정리
            if video is not None:
                try:
                    video.close()
                except Exception:
                    pass
            if audio is not None:
                try:
                    audio.close()
                except Exception:
                    pass
            
            # 2. 모든 임시 파일 삭제
            temp_files = [input_path, original_audio_path, reduced_audio_path, output_path]
            for path in temp_files:
                if path and os.path.exists(path):
                    try:
                        os.remove(path)
                    except Exception as e:
                        # 삭제 실패 로그 (디버깅용, 사용자에게는 보이지 않음)
                        pass
            
            # 3. 최종 메모리 정리
            gc.collect()