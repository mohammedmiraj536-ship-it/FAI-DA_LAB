import csv
import json

import requests

def calculate_grade(total):
    """Return a grade based on the student's total marks."""
    if total >= 250:
        return "A"
    if total >= 200:
        return "B"
    if total >= 150:
        return "C"
    return "D"


def process_students(filename):
    """Read the CSV file and build a list of student dictionaries."""
    students = []

    with open(filename, "r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"roll_no", "name", "python", "java", "maths"}
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise ValueError("CSV file is missing one or more required columns.")

        for row in reader:
            marks = [
                int(row["python"]),
                int(row["java"]),
                int(row["maths"]),
            ]
            total = sum(marks)
            student = {
                "roll_no": row["roll_no"],
                "name": row["name"],
                "marks": marks,
                "total": total,
                "grade": calculate_grade(total),
            }
            students.append(student)

    return students


def fetch_api_data():
    """Fetch a small set of supplementary user details from JSONPlaceholder."""
    url = "https://jsonplaceholder.typicode.com/users"

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        users = response.json()

        if not isinstance(users, list):
            raise ValueError("API response should contain a JSON list.")

        # Keep only the fields needed for this beginner lab example.
        return [
            {
                "id": user["id"],
                "name": user["name"],
                "username": user["username"],
            }
            for user in users
        ]
    except requests.RequestException as error:
        print("API Error:", error)
    except (ValueError, KeyError, TypeError) as error:
        print("API response error:", error)

    return []


def main():
    """Process the records, combine them with API data, and save JSON."""
    try:
        students = process_students("students.csv")
    except (OSError, csv.Error, ValueError) as error:
        print("File or CSV Error:", error)
        return

    supplementary_data = fetch_api_data()
    result = {
        "students": students,
        "supplementary_data": supplementary_data,
    }

    try:
        with open("student_results.json", "w", encoding="utf-8") as json_file:
            json.dump(result, json_file, indent=4)
    except OSError as error:
        print("File Error: Could not save student_results.json:", error)
        return

    print("Student Records Processed Successfully!")
    print("Results saved in student_results.json")
    print()

    for student in students:
        print(
            "{} Total: {} Grade: {}".format(
                student["name"], student["total"], student["grade"]
            )
        )


if __name__ == "__main__":
    main()
