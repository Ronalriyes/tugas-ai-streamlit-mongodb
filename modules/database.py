
import streamlit as st
import json
import os
from datetime import datetime
from pymongo import MongoClient


@st.cache_resource
def get_database():
    client = MongoClient(
        st.secrets["MONGODB_URI"],
        serverSelectionTimeoutMS=10000
    )
    client.admin.command("ping")
    return client["ai_machine_learning"]


def get_collection(collection_name):
    return get_database()[collection_name]


def save_experiment(model_name, parameters, metrics):
    data = {
        "model_name": model_name,
        "parameters": parameters,
        "metrics": metrics,
        "created_at": datetime.now().isoformat()
    }

    try:
        collection = get_collection("experiment_history")
        collection.insert_one(data)
        return "mongodb"

    except Exception as e:
        st.warning(f"MongoDB tidak tersedia: {e}")

        folder = "data"
        os.makedirs(folder, exist_ok=True)
        file_path = os.path.join(folder, "experiment_history.json")

        try:
            if os.path.exists(file_path):
                with open(file_path, "r", encoding="utf-8") as file:
                    history = json.load(file)
            else:
                history = []

            history.append(data)

            with open(file_path, "w", encoding="utf-8") as file:
                json.dump(history, file, indent=4, ensure_ascii=False)

            return "local"

        except Exception as error:
            st.error(f"Gagal menyimpan eksperimen: {error}")
            return False


# READ
def get_experiment_history(limit=100):
    try:
        collection = get_collection("experiment_history")
        return list(
            collection.find().sort("created_at", -1).limit(limit)
        )
    except Exception:
        file_path = "data/experiment_history.json"

        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as file:
                return json.load(file)

        return []


# UPDATE
def update_experiment(experiment_id, new_data):
    try:
        from bson.objectid import ObjectId

        collection = get_collection("experiment_history")
        result = collection.update_one(
            {"_id": ObjectId(experiment_id)},
            {"$set": new_data}
        )
        return result.modified_count > 0

    except Exception as e:
        st.error(f"Gagal memperbarui eksperimen: {e}")
        return False


# DELETE
def delete_experiment(experiment_id):
    try:
        from bson.objectid import ObjectId

        collection = get_collection("experiment_history")
        result = collection.delete_one(
            {"_id": ObjectId(experiment_id)}
        )
        return result.deleted_count > 0

    except Exception as e:
        st.error(f"Gagal menghapus eksperimen: {e}")
        return False
