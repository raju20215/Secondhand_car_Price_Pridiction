# How to Upload This Project to GitHub

Follow these steps to push your local Car Price Prediction project to a new GitHub repository.

## Prerequisites
*   You must have `git` installed on your machine.
*   You must have a GitHub account.

## Step 1: Create a New Repository on GitHub
1.  Log in to your GitHub account.
2.  Click the **+** icon in the top-right corner and select **New repository**.
3.  **Repository name:** `Car_Price_Prediction` (or any name you prefer).
4.  **Description:** "An end-to-end ML app to predict used car prices using XGBoost and Streamlit."
5.  **Visibility:** Public.
6.  **Initialize:** Do **NOT** add a README, .gitignore, or License (we already created these locally).
7.  Click **Create repository**.

## Step 2: Initialize Git Locally
Open your terminal (PowerShell or Command Prompt) and navigate to your project folder:

```bash
cd "c:\Users\palra\Desktop\Agentic ai\Car_Price_Prediction"
```

Run the following commands:

1.  **Initialize Git:**
    ```bash
    git init
    ```

2.  **Add all files to staging:**
    ```bash
    git add .
    ```

3.  **Commit the files:**
    ```bash
    git commit -m "Initial commit: Complete Car Price Prediction app with XGBoost model and Streamlit UI"
    ```

4.  **Rename branch to main (standard practice):**
    ```bash
    git branch -M main
    ```

## Step 3: Connect to GitHub and Push

1.  **Add the remote origin** (Replace `YOUR_USERNAME` with your actual GitHub username):
    ```bash
    git remote add origin https://github.com/YOUR_USERNAME/Car_Price_Prediction.git
    ```

2.  **Push the code:**
    ```bash
    git push -u origin main
    ```

## Step 4: Verify
Refresh your GitHub repository page. You should see your code, the comprehensive README, and the green badges!

---

**Note:** If you have large files (like the `.pkl` model file) that exceed 100MB, you might need to use **Git LFS** (Large File Storage).
*   To install: `git lfs install`
*   To track .pkl files: `git lfs track "*.pkl"`
