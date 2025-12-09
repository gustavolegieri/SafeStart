"""
SISTEMA COMPLETO DE DETECÇÃO DE EPI - OTIMIZADO PARA ALTO FPS
Detecta Pessoa + Capacete + Óculos com controle de relé ESP32
Versão otimizada com processamento assíncrono e melhor detecção de capacete
"""

import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import os
import time
import serial
import serial.tools.list_ports
import torch
import torch.nn as nn
import ultralytics.nn as yolo_nn
from threading import Thread
from queue import Queue

# Registrar classes seguras
permitidos = []
for name in dir(nn):
    obj = getattr(nn, name)
    if isinstance(obj, type):
        permitidos.append(obj)

for sub in dir(yolo_nn):
    mod = getattr(yolo_nn, sub)
    for name in dir(mod):
        obj = getattr(mod, name)
        if isinstance(obj, type):
            permitidos.append(obj)

torch.serialization.add_safe_globals(permitidos)

# ================================================================
# CONFIGURAÇÃO
# ================================================================

MODELO_PATH = "C:\\Users\\ander\\OneDrive\\Área de Trabalho\\RC\\detector_epi\\yolo8x.pt"

# IDs das classes
ID_PERSON = 0
ID_HARDHAT = 10
ID_GOGGLES = 8

# THRESHOLDS AJUSTADOS - Capacete mais sensível
CONFIDENCE_THRESHOLD_PERSON = 0.30
CONFIDENCE_THRESHOLD_HARDHAT = 0.01  # REDUZIDO para detectar melhor
CONFIDENCE_THRESHOLD_GOGGLES = 0.30

# OTIMIZAÇÕES DE PERFORMANCE
IMGSZ_INFERENCIA = 640
RESOLUCAO_DISPLAY = (1280, 720)
USAR_HALF_PRECISION = True
PULAR_FRAMES = 1

FPS_ALVO = 60
PASTA_SAIDA = "resultados_epi_completo"
os.makedirs(PASTA_SAIDA, exist_ok=True)

# ESP32
USAR_ESP32 = True
PORTA_SERIAL = None
BAUD_RATE = 115200

CORES = {
    'pessoa': (255, 200, 0),
    'capacete_ok': (0, 255, 0),
    'capacete_nok': (0, 0, 255),
    'oculos_ok': (0, 255, 0),
    'oculos_nok': (0, 0, 255),
    'ok': (0, 255, 0),
    'alerta': (255, 165, 0),
    'perigo': (0, 0, 255),
    'sem_deteccao': (100, 100, 100)
}

# ================================================================
# CONTROLE ESP32
# ================================================================

class ControladorESP32:
    def __init__(self, porta=None, baud_rate=115200):
        self.serial = None
        self.conectado = False
        self.ultimo_estado = None
       
        if not USAR_ESP32:
            print("💡 Controle ESP32 desativado")
            return
       
        try:
            if porta is None:
                portas = list(serial.tools.list_ports.comports())
                for p in portas:
                    if any(x in p.description.upper() for x in ['USB', 'CP210', 'CH340', 'SERIAL']):
                        porta = p.device
                        print(f"🔍 ESP32 encontrado: {p.device}")
                        break
           
            if porta:
                self.serial = serial.Serial(porta, baud_rate, timeout=1)
                time.sleep(3)
                self.serial.reset_input_buffer()
                self.serial.reset_output_buffer()
                time.sleep(0.5)
                self.conectado = True
                print(f"✅ ESP32 conectado: {porta}")
            else:
                print("⚠️ ESP32 não encontrado")
        except Exception as e:
            print(f"⚠️ Erro ESP32: {e}")
            self.conectado = False
   
    def enviar_comando(self, comando):
        if self.conectado and self.serial and comando != self.ultimo_estado:
            try:
                self.serial.write(comando.encode())
                self.ultimo_estado = comando
            except:
                pass
   
    def epi_completo(self):
        self.enviar_comando('1')
   
    def epi_incompleto(self):
        self.enviar_comando('2')
   
    def sem_epi(self):
        self.enviar_comando('3')
   
    def sem_pessoa(self):
        self.enviar_comando('0')
   
    def fechar(self):
        if self.serial:
            self.sem_pessoa()
            time.sleep(0.5)
            self.serial.close()

# ================================================================
# FUNÇÕES AUXILIARES OTIMIZADAS
# ================================================================

def calcular_area(bbox):
    x1, y1, x2, y2 = bbox
    return (x2 - x1) * (y2 - y1)

def calcular_distancia_centro(bbox, frame_shape):
    h, w = frame_shape[:2]
    centro_frame_x, centro_frame_y = w // 2, h // 2
    
    x1, y1, x2, y2 = bbox
    centro_box_x = (x1 + x2) // 2
    centro_box_y = (y1 + y2) // 2
    
    dx = centro_box_x - centro_frame_x
    dy = centro_box_y - centro_frame_y
    return (dx*dx + dy*dy) ** 0.5

def selecionar_pessoa_principal(pessoas, frame_shape):
    if not pessoas:
        return None
    
    h, w = frame_shape[:2]
    area_frame = w * h
    max_dist = ((w*w + h*h) ** 0.5) / 2
    
    melhor_pessoa = None
    melhor_score = -1
    
    for pessoa in pessoas:
        x1, y1, x2, y2 = pessoa['bbox']
        
        area_score = pessoa['area'] / area_frame
        y_centro = (y1 + y2) / 2
        posicao_score = y_centro / h
        dist_centro = calcular_distancia_centro(pessoa['bbox'], frame_shape)
        centro_score = 1 - (dist_centro / max_dist)
        
        score = area_score * 0.5 + posicao_score * 0.3 + centro_score * 0.2
        
        if score > melhor_score:
            melhor_score = score
            melhor_pessoa = pessoa
    
    return melhor_pessoa

def verificar_epis_pessoa(pessoa_bbox, deteccoes_epis):
    x1_p, y1_p, x2_p, y2_p = pessoa_bbox
    
    # MARGENS AUMENTADAS para capacete (cabeça pode estar mais alta)
    margem_x = (x2_p - x1_p) * 0.20  # Aumentado de 0.15
    margem_y_superior = (y2_p - y1_p) * 0.30  # Mais margem em cima
    margem_y_inferior = (y2_p - y1_p) * 0.15
    
    x1_exp = x1_p - margem_x
    y1_exp = y1_p - margem_y_superior  # Expande mais para cima
    x2_exp = x2_p + margem_x
    y2_exp = y2_p + margem_y_inferior
    
    epis_encontrados = {
        'capacete': None,
        'oculos': None,
        'todas_deteccoes': []
    }
    
    for det in deteccoes_epis:
        x1, y1, x2, y2 = det['bbox']
        centro_x = (x1 + x2) / 2
        centro_y = (y1 + y2) / 2
        
        if x1_exp <= centro_x <= x2_exp and y1_exp <= centro_y <= y2_exp:
            cls_id = det['cls_id']
            
            if cls_id == ID_HARDHAT:
                if epis_encontrados['capacete'] is None or det['conf'] > epis_encontrados['capacete']['conf']:
                    epis_encontrados['capacete'] = det
            elif cls_id == ID_GOGGLES:
                if epis_encontrados['oculos'] is None or det['conf'] > epis_encontrados['oculos']['conf']:
                    epis_encontrados['oculos'] = det
            
            epis_encontrados['todas_deteccoes'].append(det)
    
    return epis_encontrados

# ================================================================
# PROCESSADOR DE INFERÊNCIA ASSÍNCRONO
# ================================================================

class ProcessadorInferencia:
    def __init__(self, modelo):
        self.modelo = modelo
        self.queue_entrada = Queue(maxsize=2)
        self.queue_saida = Queue(maxsize=2)
        self.rodando = True
        self.thread = Thread(target=self._processar, daemon=True)
        self.thread.start()
    
    def _processar(self):
        while self.rodando:
            if not self.queue_entrada.empty():
                frame = self.queue_entrada.get()
                
                # INFERÊNCIA COM CONFIANÇA BAIXA para pegar mais detecções
                resultados = self.modelo.predict(
                    source=frame,
                    conf=0.15,  # Confiança bem baixa para não perder nada
                    verbose=False,
                    imgsz=IMGSZ_INFERENCIA,
                    half=USAR_HALF_PRECISION
                )
                
                pessoas = []
                deteccoes_epis = []
                
                for box in resultados[0].boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    bbox = (x1, y1, x2, y2)
                    
                    if cls_id == ID_PERSON and conf >= CONFIDENCE_THRESHOLD_PERSON:
                        pessoas.append({
                            'bbox': bbox,
                            'area': calcular_area(bbox),
                            'conf': conf
                        })
                    elif cls_id == ID_HARDHAT and conf >= CONFIDENCE_THRESHOLD_HARDHAT:
                        deteccoes_epis.append({
                            'cls_id': cls_id,
                            'bbox': bbox,
                            'conf': conf
                        })
                    elif cls_id == ID_GOGGLES and conf >= CONFIDENCE_THRESHOLD_GOGGLES:
                        deteccoes_epis.append({
                            'cls_id': cls_id,
                            'bbox': bbox,
                            'conf': conf
                        })
                
                if self.queue_saida.full():
                    try:
                        self.queue_saida.get_nowait()
                    except:
                        pass
                
                self.queue_saida.put((pessoas, deteccoes_epis))
            else:
                time.sleep(0.001)
    
    def processar_frame(self, frame):
        if self.queue_entrada.full():
            try:
                self.queue_entrada.get_nowait()
            except:
                pass
        self.queue_entrada.put(frame)
    
    def obter_resultado(self):
        if not self.queue_saida.empty():
            return self.queue_saida.get()
        return None
    
    def parar(self):
        self.rodando = False
        self.thread.join(timeout=1)

# ================================================================
# DESENHO OTIMIZADO DA INTERFACE
# ================================================================

def desenhar_interface_otimizada(frame, pessoa_principal, epis, tem_capacete, tem_oculos, 
                                 status, cor_status, pessoas, stats, fps_atual, frame_count):
    h, w = frame.shape[:2]
    
    # Banner superior
    cv2.rectangle(frame, (0, 0), (w, 100), cor_status, -1)
    cv2.addWeighted(frame[0:100], 0.3, frame[0:100], 0.7, 0, frame[0:100])
    
    cv2.putText(frame, status, (20, 68),
               cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 4)
    
    # Desenhar pessoa principal
    if pessoa_principal:
        x1_p, y1_p, x2_p, y2_p = pessoa_principal['bbox']
        
        cv2.rectangle(frame, (x1_p, y1_p), (x2_p, y2_p), CORES['pessoa'], 4)
        
        # Indicador numérico
        centro_x = (x1_p + x2_p) // 2
        cv2.circle(frame, (centro_x, y1_p - 25), 18, CORES['pessoa'], -1)
        cv2.putText(frame, "1", (centro_x - 8, y1_p - 18),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        
        # Label da pessoa
        label_pessoa = f"PESSOA PRINCIPAL | {pessoa_principal['conf']*100:.0f}%"
        cv2.rectangle(frame, (x1_p, y1_p-36), (x1_p+420, y1_p), CORES['pessoa'], -1)
        cv2.putText(frame, label_pessoa, (x1_p+7, y1_p-8),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        # Desenhar área de detecção expandida (DEBUG)
        margem_x = (x2_p - x1_p) * 0.20
        margem_y_sup = (y2_p - y1_p) * 0.30
        margem_y_inf = (y2_p - y1_p) * 0.15
        x1_debug = int(x1_p - margem_x)
        y1_debug = int(y1_p - margem_y_sup)
        x2_debug = int(x2_p + margem_x)
        y2_debug = int(y2_p + margem_y_inf)
        cv2.rectangle(frame, (x1_debug, y1_debug), (x2_debug, y2_debug), 
                     (128, 128, 128), 1, cv2.LINE_AA)
        
        # Desenhar EPIs
        if epis:
            for epi_det in epis['todas_deteccoes']:
                x1, y1, x2, y2 = epi_det['bbox']
                cls_id = epi_det['cls_id']
                
                if cls_id == ID_HARDHAT:
                    cor = CORES['capacete_ok']
                    emoji = "⛑️✅"
                elif cls_id == ID_GOGGLES:
                    cor = CORES['oculos_ok']
                    emoji = "👓✅"
                else:
                    continue
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), cor, 3)
                
                label = f"{emoji} {epi_det['conf']*100:.0f}%"
                cv2.rectangle(frame, (x1, y1-34), (x1+160, y1), cor, -1)
                cv2.putText(frame, label, (x1+5, y1-6),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Painel lateral
    painel_w = 480
    painel_h = 380
    painel_y = 110
    cv2.rectangle(frame, (10, painel_y), (10+painel_w, painel_y+painel_h), 
                 (30, 30, 30), -1)
    cv2.rectangle(frame, (10, painel_y), (10+painel_w, painel_y+painel_h), 
                 cor_status, 3)
    
    y_text = painel_y + 40
    
    cv2.putText(frame, "STATUS DO SISTEMA", (20, y_text),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
    y_text += 45
    
    if pessoa_principal:
        cv2.putText(frame, f"Pessoas detectadas: {len(pessoas)}", 
                   (25, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        y_text += 35
        
        cap_status = "✅ OK" if tem_capacete else "❌ AUSENTE"
        cap_cor = (0, 255, 0) if tem_capacete else (0, 0, 255)
        cv2.putText(frame, f"Capacete: {cap_status}", 
                   (25, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.65, cap_cor, 2)
        y_text += 35
        
        ocl_status = "✅ OK" if tem_oculos else "❌ AUSENTE"
        ocl_cor = (0, 255, 0) if tem_oculos else (0, 0, 255)
        cv2.putText(frame, f"Oculos: {ocl_status}", 
                   (25, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ocl_cor, 2)
        y_text += 55
    else:
        cv2.putText(frame, "Nenhuma pessoa detectada", (25, y_text),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 2)
        y_text += 110
    
    # Estatísticas
    cv2.putText(frame, "ESTATISTICAS", (20, y_text),
               cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 200, 0), 2)
    y_text += 35
    
    cv2.putText(frame, f"✅ EPI Completo: {stats['epi_completo']}", 
               (25, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    y_text += 28
    
    cv2.putText(frame, f"⚠️  So capacete: {stats['so_capacete']}", 
               (25, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 165, 0), 2)
    y_text += 28
    
    cv2.putText(frame, f"⚠️  So oculos: {stats['so_oculos']}", 
               (25, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 165, 0), 2)
    y_text += 28
    
    cv2.putText(frame, f"🚨 Sem EPI: {stats['sem_epi']}", 
               (25, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    
    # Rodapé
    cv2.rectangle(frame, (0, h-65), (w, h), (30, 30, 30), -1)
    cv2.putText(frame, f"FPS: {fps_atual:.1f}", (15, h-38),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"Frames: {frame_count}", (15, h-12),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    
    cv2.putText(frame, "Modelo: YOLOv9e - Capacete Otimizado", (w-400, h-38),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 255), 2)
    
    controles = "ESC: Sair | S: Salvar | ESPACO: Pausar"
    cv2.putText(frame, controles, (w//2-220, h-12),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

# ================================================================
# SISTEMA PRINCIPAL OTIMIZADO
# ================================================================

def sistema_deteccao_epi():
    print("\n" + "="*70)
    print("🎯 SISTEMA DE DETECÇÃO DE EPI - DETECÇÃO MELHORADA DE CAPACETE")
    print("="*70)
    print(f"📦 Modelo: {os.path.basename(MODELO_PATH)}")
    print(f"🚀 Resolução inferência: {IMGSZ_INFERENCIA}px")
    print(f"⚙️  Threshold Capacete: {CONFIDENCE_THRESHOLD_HARDHAT} (REDUZIDO)")
    print(f"⚙️  Threshold Óculos: {CONFIDENCE_THRESHOLD_GOGGLES}")
    print("="*70 + "\n")
   
    esp32 = ControladorESP32(porta=PORTA_SERIAL, baud_rate=BAUD_RATE)
   
    print("🤖 Carregando modelo YOLO...")
    try:
        modelo = YOLO(MODELO_PATH)
        
        # Warm-up do modelo
        print("🔥 Warm-up do modelo...")
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        modelo.predict(dummy, conf=0.5, verbose=False, imgsz=IMGSZ_INFERENCIA)
        
        print("✅ Modelo carregado e otimizado!\n")
        
    except Exception as e:
        print(f"❌ ERRO ao carregar modelo: {e}")
        esp32.fechar()
        return
   
    print("📸 Abrindo webcam...")
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Nenhuma webcam disponível")
            esp32.fechar()
            return
   
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, RESOLUCAO_DISPLAY[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUCAO_DISPLAY[1])
    cap.set(cv2.CAP_PROP_FPS, FPS_ALVO)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
   
    print("✅ Webcam conectada!\n")
    print("="*70)
    print("⌨️  CONTROLES:")
    print("   ESC/Q = Sair | S = Salvar Imagem | ESPAÇO = Pausar")
    print("="*70 + "\n")
   
    processador = ProcessadorInferencia(modelo)
   
    pausado = False
    frame_count = 0
    fps_atual = 0
    tempo_inicio = time.time()
    ultimo_calculo_fps = tempo_inicio
    frames_desde_calculo = 0
    
    stats = {
        'epi_completo': 0,
        'so_capacete': 0,
        'so_oculos': 0,
        'sem_epi': 0,
        'sem_pessoa': 0
    }
    
    ultimo_resultado = ([], [])
    pessoa_principal = None
    epis = None
    tem_capacete = False
    tem_oculos = False
    status = "👤 AGUARDANDO PESSOA"
    cor_status = CORES['sem_deteccao']
   
    print("🎬 Sistema iniciado! Aguardando detecções...\n")
   
    try:
        while True:
            if not pausado:
                ret, frame = cap.read()
                if not ret:
                    break
               
                frame_original = frame.copy()
                
                if frame_count % PULAR_FRAMES == 0:
                    processador.processar_frame(frame.copy())
                
                resultado = processador.obter_resultado()
                if resultado is not None:
                    pessoas, deteccoes_epis = resultado
                    ultimo_resultado = (pessoas, deteccoes_epis)
                else:
                    pessoas, deteccoes_epis = ultimo_resultado
                
                pessoa_principal = selecionar_pessoa_principal(pessoas, frame.shape)
                
                if pessoa_principal:
                    epis = verificar_epis_pessoa(pessoa_principal['bbox'], deteccoes_epis)
                    
                    tem_capacete = (epis['capacete'] is not None)
                    tem_oculos = (epis['oculos'] is not None)
                    
                    if tem_capacete and tem_oculos:
                        status = "✅ EPI COMPLETO - ACESSO LIBERADO"
                        cor_status = CORES['ok']
                        esp32.epi_completo()
                        stats['epi_completo'] += 1
                    elif tem_capacete:
                        status = "⚠️ FALTA ÓCULOS - ACESSO NEGADO"
                        cor_status = CORES['alerta']
                        esp32.epi_incompleto()
                        stats['so_capacete'] += 1
                    elif tem_oculos:
                        status = "⚠️ FALTA CAPACETE - ACESSO NEGADO"
                        cor_status = CORES['alerta']
                        esp32.epi_incompleto()
                        stats['so_oculos'] += 1
                    else:
                        status = "🚨 SEM EPI - ACESSO BLOQUEADO"
                        cor_status = CORES['perigo']
                        esp32.sem_epi()
                        stats['sem_epi'] += 1
                else:
                    status = "👤 AGUARDANDO PESSOA"
                    cor_status = CORES['sem_deteccao']
                    esp32.sem_pessoa()
                    stats['sem_pessoa'] += 1
                    epis = None
                
                desenhar_interface_otimizada(frame, pessoa_principal, epis, tem_capacete, 
                                             tem_oculos, status, cor_status, pessoas, 
                                             stats, fps_atual, frame_count)
                
                frame_count += 1
                frames_desde_calculo += 1
                tempo_atual = time.time()
                if tempo_atual - ultimo_calculo_fps >= 1.0:
                    fps_atual = frames_desde_calculo / (tempo_atual - ultimo_calculo_fps)
                    ultimo_calculo_fps = tempo_atual
                    frames_desde_calculo = 0
           
            cv2.imshow('Sistema de Deteccao de EPI - HIGH FPS', frame)
           
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                nome = f"captura_epi_{timestamp}.jpg"
                cv2.imwrite(os.path.join(PASTA_SAIDA, nome), frame_original)
                print(f"📸 Captura salva: {nome}")
            elif key == 32:
                pausado = not pausado
                print(f"⏸️  {'Pausado' if pausado else 'Retomado'}")
   
    except KeyboardInterrupt:
        print("\n⚠️  Sistema interrompido pelo usuário")
   
    finally:
        processador.parar()
        esp32.fechar()
        cap.release()
        cv2.destroyAllWindows()
        
        tempo_total = time.time() - tempo_inicio
        
        print("\n" + "="*70)
        print("📊 RELATÓRIO FINAL DO SISTEMA")
        print("="*70)
        print(f"\n⏱️  Tempo de operação: {tempo_total:.1f}s")
        print(f"🎞️  Frames processados: {frame_count}")
        print(f"🚀 FPS médio: {frame_count/tempo_total:.1f}")
        
        print("\n📈 ESTATÍSTICAS DE CONFORMIDADE:")
        print(f"   ✅ EPI Completo: {stats['epi_completo']}")
        print(f"   ⚠️  Apenas capacete: {stats['so_capacete']}")
        print(f"   ⚠️  Apenas óculos: {stats['so_oculos']}")
        print(f"   🚨 Sem EPI: {stats['sem_epi']}")
        print(f"   👤 Sem pessoa: {stats['sem_pessoa']}")
        
        total_pessoas = stats['epi_completo'] + stats['so_capacete'] + stats['so_oculos'] + stats['sem_epi']
        if total_pessoas > 0:
            print(f"\n📊 ÍNDICE DE CONFORMIDADE:")
            print(f"   ✅ Conforme: {stats['epi_completo']/total_pessoas*100:.1f}%")
            print(f"   ⚠️  Parcial: {(stats['so_capacete']+stats['so_oculos'])/total_pessoas*100:.1f}%")
            print(f"   🚨 Não conforme: {stats['sem_epi']/total_pessoas*100:.1f}%")
        
        print("="*70 + "\n")
        
if __name__ == "__main__":
    sistema_deteccao_epi()