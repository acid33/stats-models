def main():
    data = [
        {"name": "F", "f1": 5, "f2": 1},
        {"name": "C", "f1": 5, "f2": 75},
        {"name": "A", "f1": 10, "f2": 100},
        {"name": "B", "f1": 20, "f2": 50},
        {"name": "D", "f1": 5, "f2": 25},
        {"name": "E", "f1": 35, "f2": 35},
    ]

    # Находим минимумы и максимумы для нормализации
    f1_vals = [x["f1"] for x in data]
    f2_vals = [x["f2"] for x in data]

    min_f1, max_f1 = min(f1_vals), max(f1_vals)
    min_f2, max_f2 = min(f2_vals), max(f2_vals)

    # Функция для вычисления равновзвешенного балла
    def get_score(item):
        norm_f1 = (item["f1"] - min_f1) / (max_f1 - min_f1) # if max_f1 != min_f1 else 0
        norm_f2 = (item["f2"] - min_f2) / (max_f2 - min_f2) # if max_f2 != min_f2 else 0

        # Равный вес 0.5 для каждого поля
        score = (norm_f1 * 0.5) + (norm_f2 * 0.5)
        return score

    # Сортируем по суммарному баллу
    sorted_data = sorted(data, key=get_score, reverse=True)

    for item in sorted_data:
        print(item)


if __name__ == "__main__":
    main()
