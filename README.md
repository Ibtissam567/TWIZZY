<div align="center">

<img src="accueil.png" alt="MAIA — équipe Twizy" width="80%">

# 🚗 MAIA — Reconnaissance de panneaux routiers pour la Twizy

**Logiciel Java de reconnaissance de la signalisation routière, sur image, vidéo ou webcam, avec trois moteurs au choix : CNN Keras exporté en ONNX, CNN DeepLearning4J ou application Python YOLOv8 + CNN.**

![Java](https://img.shields.io/badge/Java-8-ED8B00?logo=openjdk&logoColor=white)
![Maven](https://img.shields.io/badge/Build-Maven-C71A36?logo=apachemaven&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-2.4.13-5C3EE8?logo=opencv&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.18-005CED?logo=onnx&logoColor=white)
![DL4J](https://img.shields.io/badge/DeepLearning4J-CNN-F7931E)
![Python](https://img.shields.io/badge/Python-Keras_·_YOLOv8-3776AB?logo=python&logoColor=white)

| 🪧 Classes | 🎯 Précision du CNN | 📦 Modèle embarqué | 🎥 Sources |
|:---:|:---:|:---:|:---:|
| **80** panneaux français | **≈ 97 %** en validation | ONNX de **1,4 Mo** | image · vidéo · webcam |

📖 Détail technique complet, avec toutes les figures : [**docs/explications.md**](docs/explications.md)

</div>

---

## 📑 Sommaire

- [Fonctionnalités](#-fonctionnalités)
- [Chaîne de traitement](#%EF%B8%8F-chaîne-de-traitement)
- [Les trois moteurs de reconnaissance](#-les-trois-moteurs-de-reconnaissance)
- [Résultats](#-résultats)
- [Installation](#-installation)
- [Utilisation](#%EF%B8%8F-utilisation)
- [Structure du dépôt](#-structure-du-dépôt)
- [Limites et suite](#-limites-et-suite)
- [Équipe](#-équipe)

---

## ✨ Fonctionnalités

- Reconnaissance de panneaux sur **une image**, **une vidéo** ou **en temps réel via la webcam**.
- Choix du **moteur de classification** au lancement : ONNX, DeepLearning4J ou Python.
- Affichage du **nom du panneau** et de la **confiance** directement sur l'image.
- Interface **Swing** : écran d'accueil, choix du modèle, choix de la source.

<p align="center">
  <img src="docs/images/interface-detection.png" alt="Détection affichée dans l'application Java" width="70%">
</p>

---

## ⚙️ Chaîne de traitement

```mermaid
flowchart LR
    A["🎥 Image / vidéo<br/>webcam"] --> B["Conversion HSV<br/>masque du rouge"]
    B --> C["Cercles :<br/>ratio d'aire ≥ 0,8<br/>puis Hough"]
    C --> D["Découpe et<br/>redimension. 64×64"]
    D --> E["🧠 CNN<br/>ONNX ou DL4J"]
    E --> F["Nom du panneau<br/>+ confiance"]
    style B fill:#FBEAE7,stroke:#C0392B
    style C fill:#FDF4E1,stroke:#E0A526
    style E fill:#EAF1F7,stroke:#1F5F8B
    style F fill:#E9F5EE,stroke:#2E7D4F
```

1. **Segmentation du rouge en HSV**, plus stable que BGR face aux variations de lumière : deux plages de teinte (0–6 et 170–180), avec des seuils de saturation et de valeur.
2. **Détection des panneaux ronds**, en deux passes :
   - par **ratio d'aire** entre le contour et son cercle couvrant minimal (≥ 0,8), pour les panneaux nets ;
   - par **transformée de Hough**, pour les panneaux en partie masqués, une fois les premiers effacés du masque.
3. **Classification** de chaque disque extrait par un réseau de neurones.

<p align="center">
  <img src="docs/images/extraction-cercles.png" alt="Extraction des panneaux ronds" width="48%">
  <img src="docs/images/hough-resultat.png" alt="Cercles retrouvés par Hough" width="40%">
</p>

Une première version comparait les panneaux à des références par **matching ORB**. Elle confondait
facilement 50 et 90 km/h et échouait dès que le panneau n'était plus de face, d'où le passage aux
réseaux de neurones.

---

## 🧠 Les trois moteurs de reconnaissance

| Moteur | Où il tourne | Principe |
|---|---|---|
| **ONNX** *(recommandé)* | Java, via ONNX Runtime | CNN entraîné en Python avec Keras, exporté en ONNX : pas besoin de TensorFlow côté Java |
| **DeepLearning4J** | 100 % Java | CNN conçu et entraîné en Java (2 convolutions + couche dense), premier prototype |
| **Python** | application dédiée | YOLOv8 localise les panneaux, puis le CNN Keras les classe ; interface Tkinter propre |

### Le CNN Keras / ONNX

| Bloc | Composition |
|---|---|
| Entrée | image 64 × 64 × 3, normalisée dans [0, 1] |
| 3 blocs convolutifs | 2 × [Conv 3×3 + BatchNorm] + MaxPool + Dropout, avec 32 → 64 → 128 filtres |
| Classification | Global Average Pooling → Dense 256 + Dropout 0,4 → Dense 80 (softmax) |

Entraînement : base FTSC (*French Traffic Sign Classification*), augmentation de données (rotation,
décalage, zoom, luminosité, sans symétrie), Adam, `EarlyStopping` et `ReduceLROnPlateau`. Les classes
peu fournies sont complétées par `image_augmente.py` (luminosité, bruit, flou de bougé…).

---

## 📊 Résultats

<p align="center">
  <img src="Partie_Python/Plot/training_curves_france.png" alt="Courbes d'entraînement du CNN" width="90%">
</p>

Le CNN atteint **≈ 97 % de précision en validation** en 30 époques, avec des courbes d'apprentissage et
de validation qui restent superposées : pas de surapprentissage.

<p align="center">
  <img src="docs/images/keras-video.png" alt="Application Python sur une vidéo" width="60%">
</p>

| Approche | Comportement observé |
|---|---|
| Matching ORB | confond 50 et 90 km/h, sensible à l'angle de vue |
| CNN DeepLearning4J | reconnaît la plupart des panneaux, erreurs sur les classes rares (ex. sens unique) |
| CNN Keras → ONNX | corrige ces erreurs (sens unique bien reconnu) et tourne directement en Java |

---

## 🛠️ Installation

**Prérequis :** Java 8, Maven, OpenCV 2.4.13 (et Python 3.10 pour le moteur Python).

```bash
git clone https://github.com/Ibtissam567/TWIZZY.git
cd TWIZZY
```

1. **OpenCV** : copier `local.properties.model` en `local.properties` et y indiquer le chemin de `opencv-2413.jar`.
   Dans l'IDE, ajouter ce jar au *Java Build Path* et régler la *Native library location* sur `opencv\build\java\x64`.
2. **Compiler** :
   ```bash
   mvn clean install
   ```
3. **Moteur Python (optionnel)** : installer les bibliothèques listées dans `Partie_Python/Requirement.txt`
   (TensorFlow, Ultralytics, OpenCV, Pillow, NumPy).

---

## ▶️ Utilisation

```bash
mvn exec:java
```

1. Sur l'écran d'accueil, cliquer sur **« Entrer dans l'application »** (le bouton est caché sur l'ordinateur du bureau 😉).
2. Choisir le **moteur** : ONNX, DeepLearning4J ou Python.
3. Choisir la **source** : image, vidéo ou webcam.

<p align="center">
  <img src="docs/images/interface-modele.png" alt="Choix du modèle" width="40%">
  <img src="docs/images/interface-source.png" alt="Choix de la source" width="40%">
</p>

L'application Python peut aussi être lancée seule :

```bash
cd Partie_Python
python app_gui_irl.py
```

Des images et vidéos de test sont fournies dans `src/main/resources/rouge/`.

---

## 📁 Structure du dépôt

```text
TWIZZY/
├── src/main/java/com/logiciel/
│   ├── Main.java                  # point d'entrée
│   ├── screen/                    # HomeScreen, ChoiceCNNScreen, ChoiceSRCScreen
│   ├── engine/                    # EngineImage, EngineVideo, EngineWebcam
│   ├── processing/                # BiblioTR, ProcLib : HSV, cercles, prétraitement, prédiction
│   ├── dl4java/                   # Entrainement et ReelTimePred (DeepLearning4J)
│   └── act/, Ex01…Ex13            # exercices OpenCV : couleurs, seuillage, contours, Hough, ORB
├── ModeleONNX/                    # CNN au format ONNX + correspondance des classes
├── ModeleDL4Java/                 # modèle DeepLearning4J
├── Partie_Python/                 # entraînement Keras, export ONNX, application YOLOv8 + CNN
├── docs/                          # explications techniques et figures
├── backlog/                       # organisation des sprints
└── pom.xml
```

<details>
<summary><b>Diagramme des écrans et des moteurs</b></summary>
<br>
<p align="center"><img src="docs/images/uml-interface.png" alt="Diagramme de l'interface" width="80%"></p>
</details>

---

## 🔭 Limites et suite

- Le moteur Python lancé depuis la fenêtre Java ne trouve pas toujours l'environnement Python : il est plus fiable de lancer `app_gui_irl.py` directement.
- Dans les moteurs Java, la localisation repose sur la couleur et la forme ronde : les panneaux triangulaires ou en perspective sont mieux trouvés par le moteur Python (YOLOv8).
- Pistes : meilleure tenue de nuit et par mauvais temps, d'autres familles de panneaux, un réseau plus léger, puis un essai sur le véhicule Twizy.

---

## 👥 Équipe

Projet réalisé en équipe dans le cadre du projet Twizy de l'ENSEM Nancy : **Mo Salah, Ibtissam, Ayoub et Ali**.

Ce dépôt est maintenu par **Ibtissam EDDADSI**, élève ingénieure à l'ENSEM Nancy (Ingénierie des Systèmes Numériques, parcours Systèmes Autonomes).

[![Portfolio](https://img.shields.io/badge/Portfolio-ibtissam--eddadsi.surge.sh-B03A2E)](https://ibtissam-eddadsi.surge.sh/)
[![GitHub](https://img.shields.io/badge/GitHub-Ibtissam567-181717?logo=github)](https://github.com/Ibtissam567)
