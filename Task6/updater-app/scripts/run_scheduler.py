# scripts/run_scheduler.py
"""
Планировщик для периодического запуска обновления индекса
"""

import schedule
import time
import subprocess
import sys
from datetime import datetime
from pathlib import Path
import argparse
import logging

def run_index_update(full_reindex: bool = False, timeout_min: int = 15):
    """Запускает скрипт обновления индекса"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] 🚀 Запуск обновления индекса...")
    
    try:
        # Запускаем скрипт как subprocess для изоляции
        script_path = Path(__file__).parent / "update_index.py"

        cmd = [sys.executable, str(script_path)]
        if full_reindex:
            cmd.append("--full-reindex")
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_min*60  # 1 час таймаут
        )
        
        if result.returncode == 0:
            print(f"[{timestamp}] ✅ Обновление завершено успешно")
            if result.stdout:
                print(result.stdout[-1000:])  # Последние 1000 символов
        else:
            print(f"[{timestamp}] ❌ Ошибка обновления (код: {result.returncode})")
            if result.stderr:
                print("STDERR:", result.stderr[-2000:])
        
        return result.returncode
        
    except subprocess.TimeoutExpired:
        print(f"[{timestamp}] ⏱️  Таймаут обновления (больше {str(timeout_min)} минут)")
        return 1
    except Exception as e:
        print(f"[{timestamp}] 💥 Критическая ошибка: {e}")
        return 1

def main():
    parser = argparse.ArgumentParser(description="Планировщик обновления индекса")
    parser.add_argument('--interval', choices=['hourly', 'daily', 'test'], 
                       default='daily', help='Интервал запуска')
    parser.add_argument('--once', action='store_true', 
                       help='Запустить один раз и выйти')
    
    args = parser.parse_args()
    
    print("⏰ Планировщик обновления векторного индекса")
    print("="*50)
    
    if args.once:
        print("🔧 Запуск однократного обновления...")
        exit_code = run_index_update()
        sys.exit(exit_code)
    
    # Настройка расписания
    if args.interval == 'test':
        # Для тестирования
        schedule.every(15).minutes.do(run_index_update)
        print("📅 Режим тестирования: каждые 15 минут")
    elif args.interval == 'hourly':
        schedule.every().hour.do(run_index_update)
        print("📅 Режим почасового обновления")
    else:  # daily
        schedule.every().day.at("06:00").do(run_index_update)
        print("📅 Ежедневное обновление в 06:00")
    
    # Также запускаем при старте
    print("🔄 Первоначальный запуск...")
    run_index_update()
    
    print("\n📡 Планировщик запущен. Ожидание задач...")
    print("Нажмите Ctrl+C для остановки\n")
    
    try:
        while True:
            schedule.run_pending()
            time.sleep(60)  # Проверяем каждую минуту
            
    except KeyboardInterrupt:
        print("\n👋 Остановка планировщика...")

if __name__ == "__main__":
    main()