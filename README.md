# 🚁 Autonomous PV Cleaning Hexacopter (AI-Integrated)

### Project Abstract
Development of a heavy-lift **ZD 975mm Hexacopter** designed to autonomously detect and clean soiled Photovoltaic (PV) panels. This project addresses the energy crisis caused by dust accumulation in industrial solar farms.
View scope of my FYP here: https://lnkd.in/dp56y5zk

### System Architecture
1.  **Perception (AI):** Custom **YOLOv11** model trained on **12,000+ images** to classify "Clean" vs. "Dusty" panels.
2.  **Actuation (Cleaning):** ESP8266-controlled wet/dry cleaning mechanism triggered by AI detection.
3.  **Flight Controller:** Pixhawk 2.4.8 with Mission Planner telemetry.

### Repository Structure
* `/YOLO-Weights`: Pre-trained weights for dust detection.
* `/Arduino-Code`: Firmware for the ESP8266 cleaning actuation.
* `/CAD`: SolidWorks assembly of the cleaning attachment.
* `/Docs`: Parametric analysis and final thesis report.

### Recognition
* **1st Place:** 4th AI & IoT Exhibition (Lab Projects Category).
* **1st Place:** Mechnaical department FYP.
