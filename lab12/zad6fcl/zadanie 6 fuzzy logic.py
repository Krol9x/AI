# -*- coding: utf-8 -*-
"""
Created on Wed Feb 19 14:30:11 2025

@author: huber
"""

import skfuzzy as fuzz
import skfuzzy.control as ctrl
import numpy as np

# Zmienne wejściowe
odleglosc = ctrl.Antecedent(np.arange(0, 1001, 1), 'odleglosc')
predkosc_aktualna = ctrl.Antecedent(np.arange(0, 121, 1), 'predkosc_aktualna')

# Zmienna wyjściowa
zmiana_predkosci = ctrl.Consequent(np.arange(-50, 51, 1), 'zmiana_predkosci')

# Definicja funkcji przynależności
odleglosc['mala'] = fuzz.trapmf(odleglosc.universe, [0, 0, 250, 400])
odleglosc['srednia'] = fuzz.trimf(odleglosc.universe, [300, 500, 700])
odleglosc['duza'] = fuzz.trapmf(odleglosc.universe, [710, 750, 1000, 1000])

predkosc_aktualna['niska'] = fuzz.trapmf(predkosc_aktualna.universe, [0, 0, 20, 60])
predkosc_aktualna['srednia'] = fuzz.trimf(predkosc_aktualna.universe, [20, 60, 100])
predkosc_aktualna['wysoka'] = fuzz.trapmf(predkosc_aktualna.universe, [60, 100, 120, 120])

zmiana_predkosci['zmniejsz_duzo'] = fuzz.trapmf(zmiana_predkosci.universe, [-50, -50, -30, -10])
zmiana_predkosci['zmniejsz_malo'] = fuzz.trimf(zmiana_predkosci.universe, [-30, -10, 0])
zmiana_predkosci['bez_zmian'] = fuzz.trimf(zmiana_predkosci.universe, [-10, 0, 10])
zmiana_predkosci['zwieksz_malo'] = fuzz.trimf(zmiana_predkosci.universe, [0, 10, 30])
zmiana_predkosci['zwieksz_duzo'] = fuzz.trapmf(zmiana_predkosci.universe, [10, 30, 50, 50])

# Reguły sterowania
rules = [
    ctrl.Rule(odleglosc['mala'] & predkosc_aktualna['wysoka'], zmiana_predkosci['zmniejsz_duzo']),
    ctrl.Rule(odleglosc['mala'] & predkosc_aktualna['srednia'], zmiana_predkosci['zmniejsz_malo']),
    ctrl.Rule(odleglosc['mala'] & predkosc_aktualna['niska'], zmiana_predkosci['bez_zmian']),
    ctrl.Rule(odleglosc['srednia'] & predkosc_aktualna['wysoka'], zmiana_predkosci['zmniejsz_malo']),
    ctrl.Rule(odleglosc['srednia'] & predkosc_aktualna['srednia'], zmiana_predkosci['bez_zmian']),
    ctrl.Rule(odleglosc['srednia'] & predkosc_aktualna['niska'], zmiana_predkosci['zwieksz_malo']),
    ctrl.Rule(odleglosc['duza'] & predkosc_aktualna['wysoka'], zmiana_predkosci['bez_zmian']),
    ctrl.Rule(odleglosc['duza'] & predkosc_aktualna['srednia'], zmiana_predkosci['zwieksz_malo']),
    ctrl.Rule(odleglosc['duza'] & predkosc_aktualna['niska'], zmiana_predkosci['zwieksz_duzo'])
]

# Tworzenie systemu sterowania
system_ctrl = ctrl.ControlSystem(rules)
system = ctrl.ControlSystemSimulation(system_ctrl)

def symulacja_zatrzymania(odl_poczatkowa, pred_poczatkowa):
    odleglosc = odl_poczatkowa
    predkosc = pred_poczatkowa
    historia = []
    
    while predkosc > 0 and odleglosc > 0:
        system.input['odleglosc'] = odleglosc
        system.input['predkosc_aktualna'] = predkosc
        system.compute()
        
        zmiana = system.output['zmiana_predkosci']
        predkosc = max(0, predkosc + zmiana)  # Prędkość nie może być ujemna
        odleglosc = max(0, odleglosc - predkosc)  # Odległość też nie może być ujemna
        
        historia.append((odleglosc, predkosc, zmiana))
    
    return historia

# Przykładowa symulacja
wynik = symulacja_zatrzymania(800, 80)
for krok, (odl, pred, zm) in enumerate(wynik):
    print(f'Krok {krok+1}: Odległość = {odl:.2f}, Prędkość = {pred:.2f}, Zmiana prędkości = {zm:.2f}')
