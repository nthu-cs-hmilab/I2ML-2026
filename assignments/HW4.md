---
layout: page
title: HW4
parent: Assignments
nav_order: 4
math: true
---

# Homework 4: Denoising Autoencoders and Diffusion on Oracle Bone Characters

**Final Report and Code Submission Deadline: 12/20 11:59 PM**
{: .text-center }

<span class="nowrap-wide">[HW4 Spec (PDF)]({{ '/assets/pdf/HW4_Spec.pdf' | relative_url }})</span> · <span class="nowrap-wide">[Starter notebook]({{ '/assets/notebooks/hw4_starter.ipynb' | relative_url }})</span> · <span class="nowrap-wide">[Training data (class_chars.npz)](https://github.com/nthu-cs-hmilab/I2ML-2026/releases/download/data/class_chars.npz)</span> · <span class="nowrap-wide">[Rubbings (oracle_chars.npz)](https://github.com/nthu-cs-hmilab/I2ML-2026/releases/download/data/oracle_chars.npz)</span> · <span class="nowrap-wide">[Judge (oracle_judge.pt)](https://github.com/nthu-cs-hmilab/I2ML-2026/releases/download/data/oracle_judge.pt)</span>
{: .text-center }

## Introduction

A museum wants practice cards with many examples of each oracle bone character (甲骨文), written in clean strokes. It asks whether a model can learn from the 4,320 characters your class wrote in Homework 3, draw new ones, and clean a rubbing (拓片) with cracks and stains. You build a convolutional neural network (CNN) that cleans noisy images, then turn it into a diffusion model that draws new characters and restores rubbings. The starter notebook `hw4_starter.ipynb`, called the starter below, has most of the code. You write seven TODOs, which the starter marks with the number of the question that needs them (TODO 3, 4.1a, 4.1b, 4.2, 5.1a, 5.1b, and 5.2). Then you run the experiments and explain what you see. There is no Section 2, so that the section numbers match the starter and the slides.

Every question ends with a "Hand in:" line that lists what your report needs for it. The report is a PDF of **up to 12 pages**, figures included (Rule 7). You do not compete with your classmates on image quality. For each conclusion, show the evidence and explain it with the formulas of this handout. A blurry or failed image is still a good result if you show why it happens. A full-mark answer has four parts: the evidence (a number or a figure), an explanation with the formulas, your decision (what you conclude or choose), and one limitation (what your evidence cannot show, or another way to explain it). One limitation per section is enough, not one per question.

The datasets have been provided to you. **Do not add other datasets, features computed from other data, pre-trained models, or information collected from other sources.**

## Rules

1. This is an individual assignment. You may discuss course concepts and general approaches with classmates, but the analysis you perform, the code you submit, and the writing in your report must be your own. Do not copy another student's code, results, figures, or written explanations. **A submission that contains plagiarism (copied work) receives a score of zero for the assignment.**
2. AI tools, including coding assistants and coding agents, are permitted. If you use them, you are still responsible for understanding, checking, and being able to explain or change everything you submit. You must also submit the AI-use log described in Section 7: **a missing log, or one that shows almost no effort, costs 5 points.**
3. Write the report yourself, but you may use AI tools to help. Fixing grammar or making a paragraph clearer is fine. **Do not let an AI tool write the whole report at once**, for example by pasting your results into a chatbot and submitting what it returns. The analysis, the conclusions, and the structure must come from you. <span class="text-red-300">**A report that contains serious AI slop (long, generic text that is not about your own results) or hallucinations (claims that your experiments do not show) receives a score of zero.**</span> Simple English is fine. A short, clear explanation of what you did and why is worth more than a well-written paragraph that you cannot explain at the demo. At the demo we may ask you to explain any of your conclusions.
4. **Do not use diffusion libraries (for example `diffusers`) or pre-trained models.** Write the seven TODOs yourself, from PyTorch layers such as `nn.Conv2d` and `nn.Linear`, and use the functions of the starter and its `MyNet`. You may change the training settings if you explain why in your report. **Use the judge only to measure images, never to train a model or to change what a model draws**, for example with its gradient. **Do not use its weights to initialize or train your networks.**
5. Write the report in Traditional Chinese or English. Apart from the page limit of Rule 7, you may choose its format.
6. A free Google Colab GPU (T4) is enough for this assignment. On it, the four autoencoders of Sections 4 and 5.1 together take about 5 minutes, the diffusion network about 8 minutes, and the whole notebook about 21 minutes. Without a GPU, everything is much slower: train for fewer epochs and say so in your report. Kaggle notebooks also offer a free GPU. Use PyTorch for the networks. You may also use numpy, scipy, matplotlib, and scikit-learn.
7. Submit your work on eeclass by **12/20 11:59 PM**. **No late submission will be accepted.** The submission consists of three files:

   <table>
   <tr><th>Submission</th><th>Deadline</th></tr>
   <tr><td>A final report in the PDF format, <strong>up to 12 pages</strong>.<br>File name: <strong>HW4_final_report_{student_id}.pdf</strong></td><td rowspan="3" class="nowrap"><strong>12/20 11:59 PM</strong></td></tr>
   <tr><td>An .ipynb notebook containing all code needed to reproduce the results reported in your submission.<br>File name: <strong>HW4_code_{student_id}.ipynb</strong></td></tr>
   <tr><td>The AI-use log document.<br>File name: <strong>HW4_ai_use_{student_id}.md</strong></td></tr>
   </table>

   In the file names, replace {student_id} with your student ID, without the braces, for example HW4_code_123456789.ipynb. The 12 pages include the figures and the tables. To save space, you may combine several required figures into one figure with several panels, and the figures may be small if they stay readable. The notebook and the AI-use log do not count toward the 12 pages. **Before you submit the notebook, set `QUICK = False` in its first code cell, then restart it and run all cells from the top (in Colab: Runtime, Restart session and run all), keep the outputs, and make sure that no cell gives an error. If the notebook you submit ran with `QUICK = True`, or if your 4.1 network is still the starter's baseline, your whole report scores 0.** The starter comes with `QUICK = True`, which trains every network for one epoch only, so that you can quickly see every cell run; those numbers and figures are not for your report. When it runs from the top, the notebook you submit must train every network itself: saving and loading weights (Materials) is only for your own work sessions.

## Materials

On eeclass: the starter `hw4_starter.ipynb`, the training data `class_chars.npz` (Section 1), the rubbings `oracle_chars.npz` (the same file as in Homework 3), and the judge network `oracle_judge.pt` (5.4). The starter saves your figures in the folder `figures`, which Colab loses when it disconnects, so download them.

Before you run anything, **set `SEED` in the first code cell of the starter to your student ID**. If you change `SEED` later, restart and run all cells (in Colab: Runtime, Restart session and run all): the functions of the starter read `SEED` only when their cell runs.

Keep each network in a variable with the name the starter uses: `ae41` (4.1), `mlp` and `unet` (4.2), `ae51` (5.1), and `model, ema` (5.2). Save each one after training, for example with `torch.save(ae41.state_dict(), 'ae41.pt')`. Download the file, because Colab loses it when it disconnects; the starter shows how to load it again.

## Section 1: The Data

The file `class_chars.npz` holds the characters your class wrote in Homework 3: 4,320 images of 28 × 28 pixels from 144 students, 432 images of each of the 10 characters below. It has four arrays: `images` (4320 × 28 × 28, values from 0 to 255), `labels`, `class_names`, and `characters`.

<div class="table-wrapper"><table class="char-table">
<tr><th>Label</th><th>0</th><th>1</th><th>2</th><th>3</th><th>4</th><th>5</th><th>6</th><th>7</th><th>8</th><th>9</th></tr>
<tr><th>Name</th><td>big</td><td>sun</td><td>moon</td><td>cattle</td><td>next</td><td>field</td><td>not</td><td>arrow</td><td>time</td><td>wood</td></tr>
<tr><th>Character</th><td>大</td><td>日</td><td>月</td><td>牛</td><td>翌</td><td>田</td><td>勿</td><td>矢</td><td>巳</td><td>木</td></tr>
</table></div>

The file was built from the handwriting of Homework 3. Students who wrote modern characters or submitted no handwriting file were left out, and unusual submissions (colored ink, very small characters) were kept. Every image was converted in the same way: the color channels were averaged, the image was inverted, the median pixel value (the paper) was set to 0, and the brightest 1% of the pixels were set to 255. Each image was also enlarged and saved once with JPEG compression, so it is a little blurry. The images were shuffled, and all names and student IDs were removed, so please do not try to find out who wrote which image.

The starter scales the pixel values to the range −1 to 1: the background is dark and the strokes are bright. Figure 1 shows four images of each character.

<p class="text-center"><img src="{{ '/assets/images/HW4_Figure1.png' | relative_url }}" alt="Figure 1: four images of each of the 10 characters" style="width: 100%; max-width: 396px;"></p>

Figure 1. Four images of each character from `class_chars.npz`, as the model sees them.
{: .text-center }

**The split.** The starter keeps every tenth of the 4,320 images, `x_all[::10]`, as the 432 held-out images `x_held` (labels `y_held`), the same for every student. The other 3,888 images are the training images `x_train` (labels `y_train`). **Every network in this assignment trains on the 3,888 training images only. The held-out images are never used for training.** They show how well a network cleans images it has never seen. You may look at the held-out scores to choose your design, but never train on the held-out images.

**The rubbings.** The file `oracle_chars.npz` holds the rubbings of Homework 3: scans with cracks, dark stains, and parts of neighboring characters. No network trains on them. The starter picks ten rubbings of each character with your `SEED`, the 100 rubbings `rub` with their labels `rub_labels`, for Section 6.

## Section 3: The Forward Process (5%)

Let $$x_0$$ be a clean image. The forward process adds a little Gaussian noise at each step $$t = 1, 2, \ldots, T$$, with $$T = 1000$$. The step $$t$$ is also the noise level: the larger $$t$$, the more noise.

$$
\mathbf{x}_t = \sqrt{1-\beta_t}\;\mathbf{x}_{t-1} + \sqrt{\beta_t}\;\boldsymbol{\varepsilon}_t, \qquad \boldsymbol{\varepsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \tag{1}
$$

Here $$\varepsilon_t \sim N(0, I)$$ is an image of new random numbers from the standard normal distribution, mean 0 and variance 1. The noise variance $$\beta_t$$ grows linearly from 0.0001 at $$t = 1$$ to 0.02 at $$t = 1000$$. Write $$\alpha_t = 1 - \beta_t$$ and $$\bar\alpha_t = \alpha_1\alpha_2\cdots\alpha_t$$. Then $$x_t$$ can be computed from $$x_0$$ in one jump, without going through the steps in between:

$$
\mathbf{x}_t = \sqrt{\bar\alpha_t}\;\mathbf{x}_0 + \sqrt{1-\bar\alpha_t}\;\boldsymbol{\varepsilon}, \qquad \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \tag{2}
$$

Here $$\varepsilon$$ is again an image of standard normal noise. $$\sqrt{\bar\alpha_t}$$ is the weight of the clean image in $$x_t$$, and $$\sqrt{1-\bar\alpha_t}$$ is the weight of the noise. When $$t$$ grows, $$\sqrt{\bar\alpha_t}$$ gets smaller and $$\sqrt{1-\bar\alpha_t}$$ gets larger. In the starter, `alpha_bars[t]` is $$\bar\alpha_t$$, with `alpha_bars[0]` = 1. TODO 3 is Equation (2): `q_sample` returns $$x_t$$ for clean images, their steps $$t$$, and the noise $$\varepsilon$$.

1\. (5%) Watching a character disappear

<div class="q-body" markdown="1">

You write TODO 3, the function `q_sample`, which returns $$x_t$$ with Equation (2). The starter's two cells for this question then show one image of each of three characters (characters 0, 5 and 9 of `class_names`; you may change them) at $$t$$ = 0, 50, 100, 200, 300, 500, 700, and 1000 (Figure 2), using one noise `eps` for all steps of one image, and plot $$\sqrt{\bar\alpha_t}$$ and $$\sqrt{1-\bar\alpha_t}$$ against $$t$$.

<p class="text-center"><img src="{{ '/assets/images/HW4_Figure2.png' | relative_url }}" alt="Figure 2: one row of the figure, a clean image at t = 0 followed by empty boxes for t = 50 to 1000" style="width: 100%; max-width: 539px;"></p>

Figure 2. One row of your figure. Your noisy images take the place of the question marks.
{: .text-center }

**Answer in your report:**

- From which step $$t$$ can you no longer recognize each of your three characters, and what is $$\bar\alpha_t$$ (`alpha_bars[t]`) at that step? You may also show your images at other steps $$t$$ to find it.
- Roughly how many of the 1000 steps still show a recognizable character?
- What is the value of $$\bar\alpha_{1000}$$? Use it to explain why sampling, which draws new images in 5.4, can start from pure noise $$N(0, I)$$ instead of from $$x_{1000}$$.

**Hand in:** your figure of one image of each of three characters at $$t$$ = 0, 50, 100, 200, 300, 500, 700, and 1000, with the same noise $$\varepsilon$$ for all steps of one image; your plot of $$\sqrt{\bar\alpha_t}$$ and $$\sqrt{1-\bar\alpha_t}$$ against $$t$$; and your answers to the questions above.

</div>

## Section 4: Denoising Autoencoders (11%)

A denoising autoencoder $$D$$ reads a noisy image $$x_t$$ and returns $$\hat{x}_0$$, its estimate of the clean image $$x_0$$ (the hat marks an estimate). We make $$x_t$$ with Equation (2) at one chosen step $$t$$ (Figure 3). In 4.1 and 4.2, this step is `T_AE` = 200 (AE stands for autoencoder). The autoencoder is trained to minimize

$$
L_{AE} = \mathbb{E}_{\mathbf{x}_0,\, t,\, \boldsymbol{\varepsilon}} \left\lVert\, \mathbf{x}_0 - D\!\left(\sqrt{\bar\alpha_t}\;\mathbf{x}_0 + \sqrt{1-\bar\alpha_t}\;\boldsymbol{\varepsilon},\; t\right) \right\rVert^2 \tag{3}
$$

<p class="text-center"><img src="{{ '/assets/images/HW4_Figure3.png' | relative_url }}" alt="Figure 3: clean image plus noise gives the noisy input, which D maps to an estimate compared by MSE with the clean target" style="width: 100%; max-width: 533px;"></p>

Figure 3. A denoising autoencoder reads the noisy image $$x_t$$ and returns $$\hat{x}_0$$, an estimate of the clean image $$x_0$$.
{: .text-center }

In Equation (3), $$\lVert\cdot\rVert^2$$ is the mean of the squared differences over the 784 pixels, and the expectation is the average over the clean images $$x_0$$, the steps $$t$$, and the noise $$\varepsilon$$. In 4.1 and 4.2, every step $$t$$ is `T_AE`. $$D$$ also gets $$t$$, but the networks of 4.1 and 4.2 do not use it: the `use_t` switch of 5.1 turns it on. In the code, every batch draws new noise $$\varepsilon$$, and `F.mse_loss`, the mean over the pixels and the images of the batch, takes the place of $$\lVert\cdot\rVert^2$$ and the expectation. TODO 4.1a computes $$x_t$$ and this loss inside `train_ae`.

`train_ae` takes the class of a network, for example `train_ae(MyAutoencoder)`, or a `lambda` that builds the network, for example `train_ae(lambda: MyAutoencoder(skips=True))`. It trains the network on the 3,888 training images for `AE_EPOCHS` = 25 epochs, and after every epoch it measures the loss on the held-out images. It returns the network, the training and the held-out loss of every epoch, and the training time in seconds.

To score a network, the starter's `held_noisy(t)` noises the held-out images to step $$t$$. It returns `xt, tt`: the noisy images and the step of each image. It always draws the same noise, so every network is scored on exactly the same noisy images. The scores compare the output of the network with the clean images in two ways. **PSNR** (Peak Signal-to-Noise Ratio) is the mean squared error between the output and the clean image on a log scale, in decibels (dB). Higher is better. **SSIM** (Structural Similarity Index) compares small patches of the two images. It is lower for blurry images, and 1 means identical.

The autoencoders do not use the labels. The experiment cells of the starter call `torch.manual_seed(SEED)` before each experiment, so that your results can be reproduced; do the same in the cells you add.

4.1 (5%) Your first CNN

<div class="q-body" markdown="1">

You write TODO 4.1a in `train_ae`, and TODO 4.1b, your encoder-decoder in place of the baseline in `MyAutoencoder`. In the starter, `MyAutoencoder` is a baseline that runs: two 3 × 3 convolutions, which keep the image at 28 × 28. This baseline is only there so that the notebook runs: a report whose 4.1 network is still the baseline scores 0 (Rule 7). Your 4.1 network is an encoder-decoder from 28 × 28 down to a 7 × 7 bottleneck and back (Figure 4), built as one `MyAutoencoder` class with two switches, `skips` (TODO 4.2) and `use_t` (TODO 5.1b), both `False` by default, so that the same code serves 4.1, 4.2, 5.1, and 5.2.

<p class="text-center"><img src="{{ '/assets/images/HW4_Figure4.png' | relative_url }}" alt="Figure 4: encoder-decoder from 28 × 28 through 14 × 14 to a 7 × 7 bottleneck and back to 28 × 28" style="width: 100%; max-width: 376px;"></p>

Figure 4. An encoder-decoder shrinks the image down to a bottleneck and grows it back.
{: .text-center }

The starter's cells then train it as `ae41`, which 4.2, 5.3, and 6.1 use again, and score it on the held-out images noised to `T_AE`. **Aim for a held-out PSNR of at least `AE_PSNR_PASS` = 20.0 dB. If you cannot reach it, report what you tried, and go on. With that report, missing the target costs no points by itself.**

**Hand in:** the number of trainable parameters of your network, the training time, and the hardware; a plot of the training and the held-out loss against the epoch; the held-out PSNR and SSIM at `T_AE`, and what you tried if the PSNR stays below `AE_PSNR_PASS`; a figure of the 8 held-out images `x_held[:8]` in 3 rows: noisy, the output of your network, clean; and your architecture: the layers, the channels, and the output size of every layer.

</div>

4.2 (6%) Which design choices matter?

<div class="q-body" markdown="1">

You write TODO 4.2, the `skips` switch of `MyAutoencoder`: a skip connection concatenates the feature maps of the encoder to the decoder layer of the same image size, which makes your encoder-decoder a U-Net. The starter's cells then train `MLPAutoencoder` as `mlp` and the U-Net `MyAutoencoder(skips=True)` as `unet` (Figure 5), with the same `T_AE` and the same number of epochs as `ae41`, so that the three networks compare fairly. The cells compare them with `ae41`, which is not trained again. Keep `mlp` and `unet`: 6.1 uses both again, and 5.3 uses `unet`.

<p class="text-center"><img src="{{ '/assets/images/HW4_Figure5.png' | relative_url }}" alt="Figure 5: the MLP, the conv autoencoder, and the U-Net with skip connections" style="width: 100%; max-width: 568px;"></p>

Figure 5. The three networks of 4.2. The MLP is `MLPAutoencoder` of the starter, with two hidden layers of 1024 units. The conv autoencoder is your 4.1 network, and the U-Net is the same network with skip connections, which concatenate the encoder's feature maps to the decoder's.
{: .text-center }

**Answer in your report:**

- After $$n$$ layers of 3 × 3 convolutions with stride 1, how large is the area of the input that one output pixel can see, its receptive field? How many pixels wide is it?
- How does a convolution with stride 2 change how fast the receptive field grows in the layers after it?
- How do the MLP and the two CNNs compare in PSNR and SSIM, given their numbers of parameters, and why?
- Which information is lost in the 7 × 7 bottleneck? Use your images as evidence.
- Which information do the skip connections give back to the decoder? Use your images as evidence.

**Hand in:** a table with one row per network (`MLPAutoencoder`, your 4.1 network, and the U-Net `MyAutoencoder(skips=True)`) and the number of trainable parameters, the training time, and the held-out PSNR and SSIM at `T_AE`; a figure of the 8 held-out images `x_held[:8]` in 5 rows: noisy, MLP, your 4.1 network, U-Net, clean; the training and the held-out loss curves of the three networks; and your answers to the questions above.

</div>

## Section 5: Diffusion (20%)

In 5.1 your autoencoder learns the step $$t$$ of its input. In 5.2 it becomes the diffusion network: it also gets the label and predicts the noise. In 5.3 you compare it with your 4.1 network, the 4.2 U-Net, and your 5.1 network, and see why diffusion removes the noise step by step instead of in one pass. In 5.4 it draws new characters. As in Section 4, the experiment cells call `torch.manual_seed(SEED)` before each experiment, so that your results can be reproduced.

5.1 (4%) Telling the network how noisy the image is

<div class="q-body" markdown="1">

A diffusion model uses one network for all noise levels, so the network must be told the step $$t$$ of its input: at $$t = 50$$ it should change the image only a little, and at $$t = 500$$ a lot. The autoencoders of 4.1 and 4.2 saw only `T_AE`, so they never needed it; 5.3 tests them at other steps. `step_embedding` turns $$t$$ into $$d$$ numbers between −1 and 1: it reads $$d/2$$ waves of different speeds at $$t$$, a sine and a cosine of each, so every $$t$$ gets its own set of numbers (Figure 6, top). The slow waves say roughly how noisy the image is, and the fast waves add the details. This is the position encoding of a Transformer, with the step $$t$$ in place of the position in a sentence. If you want to know more, the optional video [youtu.be/dWkm4nFikgM](https://youtu.be/dWkm4nFikgM) explains it. The step embedding of a step $$t$$ is

$$
\mathrm{emb}(t) = \left[\, \sin(t f_0),\ \ldots,\ \sin(t f_{d/2-1}),\ \cos(t f_0),\ \ldots,\ \cos(t f_{d/2-1}) \,\right]
$$

where $$f_k = 10000^{-k/(d/2)}$$ for $$k = 0, 1, \ldots, d/2 - 1$$, so $$f_0 = 1$$ is the fastest wave.

You write TODO 5.1a, `step_embedding(t, d)` with $$d$$ = 128 (`emb_dim`), and TODO 5.1b, the `use_t` switch of `MyAutoencoder`. With `use_t=True`, the step embedding goes through a small MLP (`nn.Linear(d, d)`, `nn.SiLU()`, `nn.Linear(d, d)`). Each block maps it to its number of channels with `nn.Linear(d, channels)` and adds it to every pixel of its feature maps (Figure 6, bottom), so the same filters can act differently at different noise levels. `MyNet` of 5.2 adds the label to the step embedding in the same way. The starter's cell then trains `MyAutoencoder(skips=True, use_t=True)` on steps 1 to 500 (500 is the largest $$t$$ in 5.3) and keeps it as `ae51`.

<p class="text-center"><img src="{{ '/assets/images/HW4_Figure6.png' | relative_url }}" alt="Figure 6: top, waves of different speeds read at t = 50 and t = 500; bottom, the step embedding goes through a small MLP and a linear layer and is added to every block's feature maps" style="width: 100%; max-width: 563px;"></p>

Figure 6. Top: `step_embedding(t, d)`, which you write, reads waves of different speeds at $$t$$, so $$t = 50$$ and $$t = 500$$ get two different sets of numbers. Bottom: with `use_t`, every block adds the step embedding, mapped to its channels, to its feature maps.
{: .text-center }

**Answer in your report:**

- Where does your network use $$t$$, and how?
- Why must a network that cleans every noise level be told how noisy its input is?

**Hand in:** the number of trainable parameters and the training time of `MyAutoencoder(skips=True, use_t=True)`; and your answers to the questions above.

</div>

5.2 (6%) From autoencoder to diffusion network

<div class="q-body" markdown="1">

A diffusion network $$\varepsilon_\theta(x_t, t, y)$$, where $$\theta$$ stands for its weights, reads the noisy image $$x_t$$, its step $$t$$, and the label $$y$$ of the character, and predicts the noise $$\varepsilon$$ that was added (Figure 7). It is trained to minimize

$$
L = \mathbb{E}_{\mathbf{x}_0,\, y,\, t,\, \boldsymbol{\varepsilon}} \left\lVert\, \boldsymbol{\varepsilon} - \varepsilon_\theta\!\left(\sqrt{\bar\alpha_t}\;\mathbf{x}_0 + \sqrt{1-\bar\alpha_t}\;\boldsymbol{\varepsilon},\; t,\; y\right) \right\rVert^2 \tag{4}
$$

<p class="text-center"><img src="{{ '/assets/images/HW4_Figure7.png' | relative_url }}" alt="Figure 7: the noisy input with step t and label y goes into the diffusion network, whose output is compared by MSE with the added noise" style="width: 100%; max-width: 540px;"></p>

Figure 7. The diffusion network reads the noisy image, the step, and the label, and returns the noise.
{: .text-center }

where $$t$$ is drawn uniformly from 1 to $$T$$, and $$x_0$$ and $$y$$ come from the training images. Equation (4) is Equation (3) with another target: the network must return the noise $$\varepsilon$$ instead of the clean image $$x_0$$. TODO 5.2 computes $$x_t$$ and this loss inside `train`.

You write TODO 5.2 in `train`, which differs from TODO 4.1a only in the target. `MyNet` is given in the starter: it is your 5.1 network with the label $$y$$ added to the step embedding. The starter's cells then train it as `model, ema`, where `ema` is a moving average of the weights that gives cleaner images and is used in 5.3, 5.4, and Section 6. If the training loss of the last epoch, a mean over the pixels as in Equation (3), is still above 0.04, you may use more channels or more layers; say what you changed.

**Hand in:** the number of trainable parameters of `MyNet`, the training time, and the hardware; a plot of the training loss against the epoch; and what you changed in `MyNet` or its training, if anything.

</div>

5.3 (4%) Comparing the denoising networks

<div class="q-body" markdown="1">

The diffusion network `ema` predicts the noise $$\hat\varepsilon$$ in a noisy image $$x_t$$. Solving Equation (2) for $$x_0$$ turns this prediction into $$\hat{x}_0$$, an estimate of the clean image:

$$
\hat{\mathbf{x}}_0 = \frac{\mathbf{x}_t - \sqrt{1-\bar\alpha_t}\;\hat{\boldsymbol{\varepsilon}}}{\sqrt{\bar\alpha_t}} \tag{5}
$$

One pass of `ema` gives $$\hat{x}_0$$, just as an autoencoder of Section 4 cleans an image in one pass. `ema` knows the step $$t$$ and the label $$y$$. So why does the diffusion model not stop here? Why does `sample` of 5.4 run `ema` once for every step, 1000 times, with Equation (6) (one step of it removes a little of the predicted noise and adds a little new noise)? The last question of 5.3 asks you to answer this with an experiment.

The starter's cells run `ae41`, `unet`, and `ae51` on the held-out images noised to $$t$$ = 100, `T_AE`, and 500. They let `ema` predict $$\hat\varepsilon$$, turn it into $$\hat{x}_0$$ with Equation (5), and score all four (Figure 8). At $$t$$ = 500 they also start `sample` from the same noisy images, with the true labels, and remove the noise step by step down to $$t$$ = 0: `sample` is the sampler of 5.4, which applies Equation (6) from a given step instead of from pure noise. Then they show $$\hat{x}_0$$ and the result of `sample` one above the other, and print the PSNR of both on these 8 images. Look at the PSNR of $$\hat{x}_0$$ at $$t$$ = 500 in your table, then at the two rows of images. No new training is needed.

<p class="text-center"><img src="{{ '/assets/images/HW4_Figure8.png' | relative_url }}" alt="Figure 8: layout of 6 rows: noisy, 4.1, 4.2 U-Net, 5.1, diffusion via Equation (5), and clean" style="width: 100%; max-width: 530px;"></p>

Figure 8. The layout of your figure at `T_AE`: the 8 held-out images `x_held[:8]` in 6 rows. In the diffusion row, $$\hat{x}_0$$ comes from $$\hat\varepsilon$$ with Equation (5). Your outputs take the place of the empty boxes.
{: .text-center }

**Answer in your report:**

- At each $$t$$ (100, 200, 500), which network is best, and why? Base your answer on PSNR, SSIM, and the images.
- Why can a network that predicts noise also clean images?
- At $$t$$ = 500, $$\hat{x}_0$$ and `sample` start from the same noisy images, and both use `ema`, which knows $$t$$ and the label. Compare them, in the images and in PSNR. Why can one pass not give a sharp character, while `sample` can give a sharp character by going step by step? Hint: Equation (4) is a squared error. Many different clean images could have produced the same $$x_t$$. Which single image has the smallest squared error on average over all of them, when each clean image is counted by how likely it is?

**Hand in:** a table of the held-out PSNR and SSIM at $$t$$ = 100, `T_AE`, and 500, with one row for the noisy images themselves and one for each of the four networks: your 4.1 network, the 4.2 U-Net, your 5.1 network, and $$\hat{x}_0$$ of the diffusion network; a figure of the 8 held-out images `x_held[:8]` at `T_AE` in 6 rows: noisy, your 4.1 network, the 4.2 U-Net, your 5.1 network, $$\hat{x}_0$$ of the diffusion network, clean; two figures of the same 8 images: one at $$t$$ = 100 in 4 rows (noisy, the 4.2 U-Net, your 5.1 network, $$\hat{x}_0$$), and one at $$t$$ = 500 in 6 rows (noisy, the 4.2 U-Net, your 5.1 network, $$\hat{x}_0$$, the result of `sample` from the same noisy images, clean), with the PSNR of $$\hat{x}_0$$ and of `sample` on these 8 images; and your answers to the questions above.

</div>

5.4 (6%) Drawing new characters

<div class="q-body" markdown="1">

To draw new images, the function `sample` of the starter starts from pure noise $$x_T \sim N(0, I)$$ and applies Equation (6) once for every step $$t = T, T-1, \ldots, 1$$ (Figure 9). You do not write this loop. You only call `sample`.

$$
\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\;\hat{\boldsymbol{\varepsilon}}\right) + \sqrt{\beta_t}\;\mathbf{z} \tag{6}
$$

Here $$\hat\varepsilon = \varepsilon_\theta(x_t, t, y)$$ is the noise that the network predicts, and $$z \sim N(0, I)$$ is new noise for $$t > 1$$, with $$z = 0$$ at the last step $$t = 1$$. Each step removes part of the predicted noise and then adds a little new noise with variance $$\beta_t$$. In the starter, <code class="wrap">images, saved = sample(ema, labels, keep=[1000, 900, 800, 700, 600, 500, 400, 300, 200, 100, 50, 0])</code> draws one image for each label and returns two values: the images at $$t$$ = 0, and a dict `saved`, in which `saved[t]` holds the images $$x_t$$ at every step $$t$$ of `keep`.

<p class="text-center"><img src="{{ '/assets/images/HW4_Figure9.png' | relative_url }}" alt="Figure 9: pure noise at x_1000 followed by empty boxes down to x_0" style="width: 100%; max-width: 552px;"></p>

Figure 9. Sampling goes from pure noise to a character. The argument `keep` lists the steps $$t$$ at which `sample` saves $$x_t$$.
{: .text-center }

A new character has no clean image to compare with, so PSNR cannot score it. Instead the starter gives you a judge. **The judge** is a small CNN, trained by the TAs on the characters of 115 students. The starter prints its accuracy on `x_held`, 98.6%, but `x_held` is held out from your networks, not from the judge: the judge trained on most of these images, so this is close to its training accuracy. On the characters of the other 29 students, which it never saw in training, it classifies 93.3% of the images correctly; compare your generated images with this number. The judge is sometimes wrong about a good image and right about a bad one, so always look at the images too when you report its numbers. `pred, _ = judge_predict(images)` returns its predicted labels. Its code is the class `OracleJudge` in the starter. You may study it and borrow its ideas, but not its weights, for your own networks, and you may only use it to measure images.

The judge looks at one image at a time. To measure the whole set of new images, use the **FID** (Fréchet Inception Distance). FID measures how different two sets of images are, from the mean and the spread of their features: the numbers that a CNN computes for each image before its last layer. It is low when the two sets look alike and vary in the same way. The usual FID takes the features from a CNN called Inception; the starter's `fid` takes them from the judge.

The starter's cells draw 8 images of each character with `sample`, show them in 10 rows, one per character, and count how many the judge classifies correctly. They also show the reverse process of a few samples, and compute the FID of 200 generated images, 20 of each character, and of the 200 real held-out images `x_held[:200]`, both against the training images.

**Answer in your report:**

- Which characters does the model draw best, and which worst? Base your answer on the images as well as on the judge's counts.

**Hand in:** 8 generated images of each character, in 10 rows, one per character; the images $$x_t$$ of the reverse process of a few samples at $$t$$ = 1000, 900, ..., 100, 50, 0; how many of the 8 images of each character the judge classifies correctly; the FID of 200 generated images, 20 of each character, against the training images, and the FID of the 200 real held-out images `x_held[:200]` against the training images; and your answers to the questions above.

</div>

## Section 6: Restoring Rubbings (14%)

The damage on a rubbing (cracks, dark stains, black borders, and parts of neighboring characters) is not the Gaussian noise of Equation (2). Every network in this assignment learned only one thing: to take $$x_t$$ of Equation (2) and remove its Gaussian noise. None of them has seen a crack or a stain, and a rubbing as it is does not look like any input they were trained on.

So in Section 6 the noise is a tool, not the damage you want to remove. You add Gaussian noise to the rubbing yourself, up to a step $$t_0$$. Here $$t_0$$ is a step $$t$$ of Section 3, the noise level you start from: the larger $$t_0$$, the more noise. The noise covers small cracks and stains, so the noisy rubbing looks like the $$x_t$$ that the networks were trained on. The network then removes the noise and draws strokes in place of the damage. More noise covers more damage, but it also covers more of the character, so the network has less of the rubbing to follow: at $$t_0$$ = 100 the noisy rubbing keeps $$\sqrt{\bar\alpha}$$ = 0.95 of the rubbing, and at $$t_0$$ = 700 only 0.08. 6.2 measures this trade-off.

A rubbing has no clean original, so PSNR cannot score the result. Two measures do. The first is the judge of 5.4. It has never seen a rubbing, and on the rubbings themselves it is right only about 47% of the time. The second is **the distance** `rms_distance(a, b)`, the root-mean-square difference of the pixel values of two images, one distance for each pair. A smaller distance to the rubbing means that the output is more like the rubbing. The judge is not always right, so look at the images too.

`rub_noisy(t0)` noises the 100 rubbings `rub` to $$t_0$$, always with the same noise, so every network sees exactly the same noisy rubbings. You may give the diffusion network the true labels `rub_labels`, because whoever restores a rubbing knows which character it shows. The cells of the starter call `torch.manual_seed(SEED)` first, so that your results can be reproduced.

6.1 (6%) Cleaning rubbings in one pass

<div class="q-body" markdown="1">

You write no new code. The starter's cells noise the 100 rubbings to `T_AE`, the step at which every network of Section 4 was trained, and clean them with one pass of each network, without training any of them again: `mlp`, `ae41`, and `unet` of Section 4, `ae51` of 5.1, and $$\hat{x}_0$$ of `ema` with Equation (5) (Figure 10). They score each output with the judge and `rms_distance`, and show one rubbing of each character with the output of every network. The five networks know different things: the three of Section 4 know neither the step nor the label, `ae51` knows the step, and `ema` knows both.

<p class="text-center"><img src="{{ '/assets/images/HW4_Figure10.png' | relative_url }}" alt="Figure 10: layout of 7 rows: rubbing, noisy rubbing, MLP, 4.1, 4.2 U-Net, 5.1, diffusion via Equation (5)" style="width: 100%; max-width: 557px;"></p>

Figure 10. The layout of your figure: one rubbing of each character, `rub[::10]`, in 7 rows: the rubbing, the rubbing noised to `T_AE`, and the outputs of the five networks. In the diffusion row, $$\hat{x}_0$$ comes from $$\hat\varepsilon$$ with Equation (5). Your outputs take the place of the empty boxes.
{: .text-center }

**Answer in your report:**

- What does each network change in a rubbing? Look at the images, not only at the judge's numbers.
- Does the judge classify the outputs better or worse than the rubbings themselves, and why?
- Rank the five networks by how many rubbings the judge classifies correctly and by `rms_distance`. Some gaps are only a few rubbings out of 100, and another draw of the noise can move a count by about 3, so decide which differences are large enough to be worth explaining. Explain those differences with what each network knows (the step, the label) and how it was trained.

**Hand in:** a table with one row for the rubbings themselves and one for each of the five networks (`MLPAutoencoder`, your 4.1 network, the 4.2 U-Net, your 5.1 network, and $$\hat{x}_0$$ of the diffusion network): how many of the 100 rubbings the judge classifies correctly, and the average `rms_distance` between the output and the rubbing; a figure of one rubbing of each character (`rub[::10]`) in 7 rows: the rubbing, the rubbing noised to `T_AE`, and the outputs of the five networks; and your answers to the questions above.

</div>

6.2 (8%) Cleaning rubbings step by step

<div class="q-body" markdown="1">

For each of $$t_0$$ = 100, 200, 300, 500, and 700, the starter's cells noise the 100 rubbings `rub` to $$t_0$$, remove the noise step by step with `sample`, and also in one pass with $$\hat{x}_0$$ of Equation (5), and score both with the judge and `rms_distance` (Figure 11). `sample` draws new noise at every step, which is why the seed matters.

<p class="text-center"><img src="{{ '/assets/images/HW4_Figure11.png' | relative_url }}" alt="Figure 11: a rubbing is noised to t0, then denoised step by step or in one pass with Equation (5)" style="width: 100%; max-width: 525px;"></p>

Figure 11. Restoring a rubbing: noise it to $$t_0$$, then remove the noise step by step with `sample`, or in one pass with Equation (5). Your two outputs replace the empty boxes.
{: .text-center }

**Answer in your report:**

- Which $$t_0$$ would you choose to restore rubbings? Justify your choice with the two numbers of your table: how many rubbings the judge classifies correctly, and the average `rms_distance`. The two numbers may disagree: say which one matters more to you, and why.
- From which $$t_0$$ is the result no longer the character on the rubbing, but a new drawing of its label? Show it with the images and `rms_distance`.
- How does the gap between `sample` and the one-pass $$\hat{x}_0$$ change with $$t_0$$? Measure the gap by how many of the 100 rubbings the judge classifies correctly. Does it fit your explanation of the last question of 5.3?

**Hand in:** a figure of one rubbing of each character (`rub[::10]`) in 10 rows, one per character, each with the rubbing, the results of `sample` at the five $$t_0$$, and the one-pass $$\hat{x}_0$$ at the five $$t_0$$; a table of how many of the 100 rubbings the judge classifies correctly and of the average `rms_distance` to the rubbing, for the rubbings themselves ($$t_0$$ = 0) and, at every $$t_0$$, for `sample` and for $$\hat{x}_0$$; and your answers to the questions above.

</div>

**Optional: an unknown noise level.** This part is not graded, gives no points, and does not need to be in your report. In 6.1 and 6.2 you know $$t_0$$, because you added the noise yourself. On a real image you usually do not know how much noise there is. If you want to try it, `xt, tt = held_noisy((200, 800))` noises each of the 432 held-out images to its own random step between 200 and 800. Put `tt` aside and do not look at it until the end. Then try to remove the noise without it, for example by trying several steps $$t$$ and comparing the results, or by estimating the step from the noisy image itself. The held-out images have a clean original, so `psnr` tells you how close you got, and at the end `tt` tells you how good your guesses of the step were. Think about which networks can use a guessed step: the networks of Section 4 take no step at all, while `ae51` and `ema` take one.

## Section 7: AI-Use Log

The AI-use log is a Markdown file that shows how you used AI tools and how you checked what they gave you. If you used any AI tool, briefly describe:

1. What you used AI for. List the main parts of the assignment for which you used AI, such as writing or debugging code, explaining a concept, suggesting an analysis, interpreting a result, or writing or editing the report.
2. How you checked the output. For each major use, explain briefly how you checked it, for example by reading the code, running an extra experiment, or comparing the result with the data.

If you did not use any AI tools, say so in the log. You remain responsible for everything you submit, and you should be able to explain any work done with AI at the demo. **You lose 5 points if the log is missing or shows almost no effort, for example only "I used ChatGPT".**

## Grading Policy

**Report (50%)**

The percentage of each section is its share of your HW4 grade, and each question is graded with the Tier table below. The 5 points of Section 7 are 5 points out of the 100 points of HW4.

| Tier |                                                      Description                                                      | Percentage |
| :--: | :-------------------------------------------------------------------------------------------------------------------: | :--------: |
|  4   | Provides evidence, explanation, and decisions, along with a discussion of limitations or alternative interpretations. |    100%    |
|  3   |                 Provides evidence, explanation, and decisions, with coherent logic linking all three.                 |    80%     |
|  2   |              Presents results or figures, but the explanation is weak or disconnected from the evidence.              |    50%     |
|  1   |                   Only presents results without explanation, or the methodology is clearly flawed.                    |    20%     |
|  0   |                                             No answer provided, or blank.                                             |     0%     |

To grade fairly, one TA grades each section for all students, so every report is graded with the same standard.

**Demo (50%)**

**The HW4 demo is 50% of your grade.** Its date, time, location, and format will be announced later.

Feel free to ask questions! For homework-related issues, please post on the eeclass discussion forum, and the TAs will reply soon.

Good luck with the final exam and the final project.
