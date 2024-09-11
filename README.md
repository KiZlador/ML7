# Unsupervised learning. Clustering

Summary: This project is about different clustering algorithms; we will discuss how to implement and use clustering models. We will also try to combine clustering and supervised learning by adding labels of clusters as new features and measure model quality.

💡 [Tap here](https://new.oprosso.net/p/4cb31ec3f47a4596bc758ea1861fb624) **to leave your feedback on the project**. It's anonymous and will help our team make your educational experience better. We recommend completing the survey immediately after the project.

## Contents

1. [Chapter I. Preamble](#chapter-i-preamble)
2. [Chapter II. Introduction](#chapter-ii-introduction)
    1. [K-means clustering](#k-means-clustering)
    2. [Choosing the number of clusters K](#choosing-the-number-of-clusters-k)
        1. [Elbow method](#elbow-method)
        2. [Silhouette coefficient](#silhouette-coefficient)
    3. [Hierarchical clustering](#hierarchical-clustering)
    4. [DBSCAN](#dbscan)
    5. [The EM algorithm](#the-em-algorithm)
3. [Chapter III. Goal](#chapter-iii-goal)
4. [Chapter IV. Instructions](#chapter-iv-instructions)
5. [Chapter V. Task](#chapter-v-task)
    1. [Part 1](#part-1)
    2. [Part 2. Bonus](#part-2-bonus)
6. [Chapter VI. Submission](#chapter-vi-submission)

## Chapter I. Preamble

We already know what unsupervised learning is and this project will be about one of its subtasks - clustering. Clustering is the association of similar objects into groups, or clusters. Sometimes it is also called cluster analysis or segmentation. The input is the same as in the previous tasks - high dimensional feature vector, while the output is the identifier of the group to which we should dispense our vector.

It often happens in unsupervised learning that it is hard to evaluate the quality of a clustering algorithm. If we have labeled data for some of the data, we can use the similarity between the labels of two data points as a metric for determining if the two inputs “should” be assigned to the same cluster or not. Let's say you want to organize your home library. Choose four books of different genres and put each one on a separate shelf. Now it remains to deal with the genres of other works and distribute them on the shelves. Although it was possible to combine books by size or color of the cover.

Let’s provide some examples where clustering helps:

- in mapping geolocation coordinates or addresses to meaningful places and population segments
- in identification of fraud by atypical behavior: for example, cheating clicks or likes in social networks
- in splitting posts of social networks by themes

Moreover, clustering in all these examples could be used not only as a separate tool but also as a helper for other tasks, for instance, we can use the mean rent price inside the geolocation cluster as a feature to predict what hotel to suggest for the user. Another use case of clustering as a helper is to find nearest neighbors (find Approximate Nearest Neighbors to get better understanding). With this in mind we are moving to the models that can be used for clustering.

## Chapter II. Introduction

### K-means clustering

Let's consider the most popular clustering algorithm - K-means method.

The key concept of the algorithm - the centroid, or the center of the cluster. The degree of affinity (distance) to a particular center determines which cluster an object belongs to. Each cluster has its own centroid, and it is calculated as the mean of the cluster objects. But how to select centroids in the most appropriate way?

As often to fit K-means clusterization we will use an iterative algorithm. The algorithm randomly assigns a cluster number to each object, from 1 to k and then repeats 2 steps:

- Update step - calculates the centroid of each cluster
- Assignment step - each object is assigned to a new cluster whose centroid is closest to the object.

We repeat these steps until the clusters’ centroids stop changing. But there are also other ways to initialize centroids for every cluster. For example, Forgy initialization. What initialization is illustrated on the figure below? Think about what pros of such initialization. *Source: [Wikipedia](https://en.wikipedia.org/wiki/K-means_clustering)*

|![Update step 1](misc/images/update_step.png)|![Assignment step 1](misc/images/assignment_step.png)|![Update step 2](misc/images/update_step_2.png)|![Assignment step 2](misc/images/assignment_step_2.png)|
|-|-|-|-|
|Update step|Assignment step|Update step|Assignment step|

Mathematically, we find a local minimum of the following cost function, known as the distortion:

$$\sum_{n=1}^N \|\mathbf{x}_n - \boldsymbol{\mu}_{z_n}\|^2$$

where $$\boldsymbol{\mu}_k = \frac{1}{N_k}\sum_{n:z_n=k}\mathbf{x}_n$$  is the k-cluster center and $$z_n^* = \arg \min_k \| \mathbf{x}_n - \boldsymbol{\mu}_k \|^2$$ is the closest cluster of $$\mathbf{x}_n$$.

Describing the approach we miss one important detail - we took the number of clusters for granted and do not consider how to choose this value.

### Choosing the number of clusters K

The cost function of the K-means decreases as the number of clusters increases. If each object has a separate cluster, then the distance in clusters is zero. Thus, we minimize the cost function, but that’s not valid clustering: in fact, there are no clusters, only independent objects. So how to choose the best number of clusters?

#### Elbow method

In k-means clustering, the number of clusters is mostly often estimated via the “elbow method”. It implies repeated cyclic execution of the algorithm with an increasing number of clusters. Then we plot the number of clusters on the graph by X-axis and the value of distortion by Y-axis.

The value of the cost function first decreases sharply, and then reaches a plateau. This moment of transition just reflects the optimal number of clusters. In this case, the plateau begins after we add the third cluster. But this may not be the right result. Suppose we have clusters painted into 5 colors, but there are two very close clusters among. Thus, this method will not define these clusters as different ones.

![Elbow method](misc/images/elbow_method.png)

#### Silhouette coefficient

Let’s describe a stricter heuristic method for picking the number of clusters in a K-means model. This relies on spherical (not elongated) clusters.

The **"silhouette" coefficient** is calculated using the average intra-cluster distance (a) and the average distance to the nearest cluster (b) for each instance i. We define the silhouette coefficient of an instance i to be $` \text{sc}(i) = (b_i - a_i) / \max(a_i, b_i) `$. *Soruce: [Hidden Markov models for malware classification](https://www.researchgate.net/publication/272017073_Hidden_Markov_models_for_malware_classification)*

![Hidden Markov models for malware classification](misc/images/hidden_markov_models_for_malware_classification.png)

What does it mean? This coefficient varies from -1 to +1. If it equals to +1 then the instance is close to all the members of its cluster, and far from other clusters; a value of 0 means it is close to a cluster boundary; and a value of -1 means it may be in the wrong cluster. Then it is possible to calculate the **silhouette score** of a clustering K as the mean silhouette coefficient over all samples.

According to a previous example with 5 clusters, this method will show that silhouette score rises up to k=5 and then decreases sharply for higher values of k. That is, we get a peak at k=5, this is the number of clusters generated in the original dataset.

To sum up, the silhouette graph has a peak character, as opposed to the gently curved graph when using the elbow method.

### Hierarchical clustering

Now we’ll take a quick view with hierarchical clustering. It is an alternative approach to k-means clustering. It has an advantage: this technique does not require a pre-specified number of clusters to be generated as is required by the k-means.

In case of hierarchical clustering it is appropriate to consider approaches: **agglomerative** and **divisive** clustering. Take a look at popular diagram, which represents bottom-up and top-down manners:

![agglomerative and divisive diagram](misc/images/agglomerative_divisive_diagram.png)

The first technique is also known as AGNES (Agglomerative Nesting). It is a bottom-up algorithm. That is, we start from a leaf and move to the root. At each step of the algorithm, the two clusters that are the most similar are combined into a new bigger cluster (nodes). This procedure is repeated until all points become the members of just one single big cluster (root).

The inverse method is also known as DIANA (Divise Analysis) and it works in a top-down manner. We start from the root, in which all objects are included in a single cluster. At each step of iteration, the most heterogeneous cluster is divided into two. The process is iterated until all objects are in their own cluster.

A key definition in these algorithms is the measure the (dis)similarity of observations. You should chose a convenient measure of distance (i.e. Euclidean distance, Manhattan distance, etc.). In practice part you’ll explore documentation of [sklearn](https://scikit-learn.org/stable/modules/classes.html#module-sklearn.cluster) to test different metrics

### DBSCAN

DBSCAN (Density-based spatial clustering of applications with noise) is a method which operates with data density. As input, he asks for two parameters: the radius of the neighborhood and the number of neighbors. Let’s consider a simple example to understand DBSCAN technique.

There are a lot of guests in the party room. Some of them are talking in groups, some are dancing, and some people are alone or walking around with champagne. We want to divide the people in the room into groups.

But how to distinguish groups of such different forms, and even not to forget about singles? Let's try to estimate the density of the crowd around each person. Thus, density is the feature of DBSCAN.

Let’s say that a crowd has gathered next to a certain person if several other people are standing close to him. Thus, it is obvious that it is necessary to define two parameters:

1. What does "close" mean? Let's take an intuitive distance: if people can touch each other's heads, then they are close.
2. What does “several” mean? Let's say three people.
Now, let’s define two lists of guests: people in groups and hermits. Hermits are guests that don't definitely belong to any group. We’ll consider every person in the room and define a cluster it belongs to.

An iterative approach is as follows:

1. We select a random person from the crowd.
2. If there are less than three people next to him, we assign him to the list of possible hermits and choose someone else.
3. Otherwise:
    1. We exclude him from the list of people who need to get around.
    2. We give this person a green flag and create a new group in which he is so far the only inhabitant.
    3. We go around all his neighbors. If his neighbor is already on the list of potential loners or there are few other people next to him, then we have the edge of the crowd. For simplicity, you can immediately mark it with a yellow flag, join the group and continue bypassing. If the neighbor also turns out to be "green", then he does not start a new group, but joins an already created one; in addition, we add a neighbor to the bypass list of neighbors. Repeat this step until the bypass list is empty.
4. We repeat steps 1-3 until we have bypassed all the people in one way or another.
5. Now we deal with the list of hermits. If at step 3 we have already scattered all the edge ones, then only single outliers remain in it - you can finish right away. If not, then you need to somehow distribute the people remaining on the list.

![dbscan](misc/images/dbscan.gif)

Thus, DBSCAN a very useful technique, because:

- we may use it when expecting the clusters of exotic shape or we have a data with noise
- the complexity of the dataset elements does not matter
- the number of outliers does not matter if they are dispersed over a large scale

But there are some disadvantages:

- the inability to connect clusters through empty spaces, and, on the contrary, the ability to connect different clusters through long and thin clusters of high density.

### The EM algorithm

EM is the **expectation maximization** algorithm. This method is designed for clustering models that have missing data and/or hidden variables and helps to solve Gaussian mixture models (GMM). Here we suppose that all the data points are generated from a mixture of a finite number of Gaussian distributions with unknown parameters. We need to know which sample belongs to what Gaussian in order to estimate parameters of distributions. It is convenient to think about GMM as generalizing k-means clustering with respect to the covariance structure of the data. You may take a short implementation for GMM in [sklearn](https://scikit-learn.org/stable/modules/mixture.html) documentation

The goal of EM is to maximize the log likelihood of the observed data:

$$l(\boldsymbol{\theta}) = \sum_{n=1}^{N_D} \log p(\mathbf{y}_n | \boldsymbol{\theta}) = \sum_{n=1}^{N_D} \log \left[ \sum_{\mathbf{z}_n} p(\mathbf{y}_n, \mathbf{z}_n | \boldsymbol{\theta}) \right]$$

where $`\theta`$ are Gaussian parameters, $`z_n`$ zn are hidden data and $`y_n`$ are the visible variables.

The general idea of the EM method is to vary calculations from expectation step E to maximization step M. The first one is to estimate the hidden variables, and the second one is to compute MLE (maximum likelihood estimation).

In general, the EM algorithm is in repeating the following steps until convergence:

1. Expectation Step: Compute $`p(y_n, z_n | \theta)`$ In other words, does hidden sample $`z_n`$ look like it came from cluster k?
2. Maximization Step: Update the Gaussian parameters ($`\theta`$) to fit points assigned to them.

This algorithm seems to be very effective due to distribution interpretation, but there is a disadvantage. It only guarantees convergence to a local optimal point, but it does not guarantee that this local optimum is also the global one. Thus, if we start from different initial points, we may land into different configurations. Same statements holds for K-means.

## Chapter III. Goal

The goal of this task is to get a deep understanding of clustering algorithms, implement few of them and generate new features with model quality estimation.

## Chapter IV. Instructions

- This project will only be evaluated by humans. You are free to organize and name
your files as you desire.
- Here and further we use Python 3 as the only correct version of Python.
- For training deep learning algorithms you can try [Google Colab](https://colab.research.google.com/). It offers kernels
(Runtime) with GPU for free that is faster than CPU for such tasks.
- The norm is not applied to this project. Nevertheless, you are asked to be clear
and structured in the conception of your source code.
- Store the datasets in the subfolder data

## Chapter V. Task

We will continue our practice with a problem from *Kaggle.com*. In this chapter we will implement methods for clustering, tune these methods for detecting optimum number of clusters and will add these labels as features in our model and measure quality.

### Part 1

1. Provide answers to the questions:
    1. Suggest new method to initialize cluster centroids for K-means. List pros and cons of Forgy, Random Partition and your own initializations.
    2. Describe how you can use clustering to speed up KNN model? Hint - what is kd-tree.
2. Introduction - make all preprocess staff from the previous lesson
    1. Import libraries.
    2. Read train and test samples.
    3. Preprocess “interest level” feature.
    4. Create features:  'Elevator', 'HardwoodFloors', 'CatsAllowed', 'DogsAllowed', 'Doorman', 'Dishwasher', 'NoFee', 'LaundryinBuilding', 'FitnessCenter', 'Pre-War', 'LaundryinUnit', 'RoofDeck', 'OutdoorSpace', 'DiningRoom', 'HighSpeedInternet', 'Balcony', 'SwimmingPool', 'LaundryInBuilding', 'NewConstruction', 'Terrace'
3. Implement next method:
    1. Kmeans algorithm
    2. Fit cluster algorithm with 30 clusters on 'longitude' and 'latitude' features, make predict for train and test samples
    3. Calculate Silhouette score and Distortion
    4. Draw result with scatter plot, try to analyze it
    5. Add the label of cluster as a feature in lasso regression with MinMaxScaller.
    6. Print feature importance as weight of feature from lasso.
    7. Import k-means from sklearn and compare results
4. Do the same steps, but with the DBScan algorithm (try different parameters for better lasso model quality).
5. Next do the same steps as previous, but implementation of AgglomerativeClustering algorithm is not mandatory for you, you can import it from sklearn.
6. Also do the same for the Gaussian Mixture algorithm.
7. Try all these algorithms with different sets of features, which could be more efficient in cluster combination. In the checklist will be clustering for 3 features – bedrooms, bathrooms and  interest_level.
8. Compare results with complexity, speed and accuracy of these methods.

### Part 2. Bonus

1. For additional task you can try different models instead Lasso
2. You could apply optimization methods for hyperparameters of algorithms for example to find optimum number of clusters.
3. You could combine cluster features from different algorithms and apply feature selection from previous chapters.

## Chapter VI. Submission

Save your code in python JupyterNotebook. Your peer will load it and compare with basic solution. Your code should contain the answers to all mandatory questions. Task `additional` is on your own.

>Please leave feedback on the project in the [feedback form.]( https://forms.yandex.ru/cloud/646b47725d2a062a69d85892/) 
