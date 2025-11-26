import os
import numpy as np
import librosa
import tensorflow_hub as hub
import warnings

# Configurações globais
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

class BaseExtractor:
    def load_audio(self, file_path, sr=16000):
        """
        Carrega o áudio para memória.
        Apesar dos arquivos estarem padronizados, o resample (sr=16000)
        é mantido pois é um requisito técnico obrigatório da arquitetura do YAMNet,
        que não aceita 44.1kHz ou 48kHz.
        """
        try:
            # res_type='kaiser_fast' agiliza o carregamento já que não precisamos de alta precisão de resample
            audio, _ = librosa.load(file_path, sr=sr, mono=True, res_type='kaiser_fast')
            return audio
        except Exception as e:
            print(f"❌ Erro ao ler {file_path}: {e}")
            return None

class YAMNetExtractor(BaseExtractor):
    def __init__(self):
        print("🔄 Carregando YAMNet (TF Hub)...")
        self.model = hub.load('https://tfhub.dev/google/yamnet/1')
        print("✅ YAMNet pronto.")

    def extract(self, file_path):
        # YAMNet exige entrada em 16k
        audio = self.load_audio(file_path, sr=16000)
        if audio is None: return None
        
        # O modelo YAMNet processa o áudio em frames.
        # Retorna: (scores, embeddings, spectrogram)
        _, embeddings, _ = self.model(audio)
        
        # Como o áudio tem tamanho fixo (150s), a média resultará em um vetor consistente
        return np.mean(embeddings.numpy(), axis=0)

class MusicNNExtractor(BaseExtractor):
    def __init__(self):
        print("🔄 Carregando MusiCNN...")
        from musicnn.extractor import extractor
        self.extractor = extractor
        print("✅ MusiCNN pronto.")

    def extract(self, file_path):
        try:
            # Musicnn lida internamente com o carregamento, mas para manter consistência
            # podemos passar o caminho direto. O modelo 'MSD_musicnn' é robusto.
            features = self.extractor(file_path, model='MSD_musicnn', input_overlap=1, extract_features=True)
            
            if 'penultimate' in features:
                return np.mean(features['penultimate'], axis=0)
            
            # Fallback caso a chave mude em versões diferentes
            key = list(features.keys())[0]
            return np.mean(features[key], axis=0)
        except Exception as e:
            print(f"❌ Erro MusiCNN em {file_path}: {e}")
            return None

def listar_arquivos_validos(root_path):
    """Retorna lista de caminhos ignorando a pasta 'metadados'."""
    audio_files = []
    print(f"📂 Mapeando diretórios em: {root_path}")
    
    for root, dirs, files in os.walk(root_path):
        # Ignora pasta metadados (case insensitive)
        dirs[:] = [d for d in dirs if d.lower() not in ['metadados', 'metadata']]
        
        for file in files:
            # Aceita apenas MP3 conforme especificação, mas mantive outros por segurança
            if file.lower().endswith(('.mp3', '.wav', '.flac', '.m4a')):
                audio_files.append(os.path.join(root, file))
                
    return audio_files