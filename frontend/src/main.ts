import { createApp } from 'vue'
import { createRouter, createWebHashHistory } from 'vue-router'
import App from './App.vue'
import Call from './Call.vue'
import Queue from './Queue.vue'
import './style.css'

const router = createRouter({
  history: createWebHashHistory(),
  routes: [
    { path: '/', component: Call },
    { path: '/queue', component: Queue },
    { path: '/history', component: () => import('./History.vue') },
    { path: '/analysis', component: () => import('./Analysis.vue') },
    { path: '/:pathMatch(.*)*', redirect: '/' },
  ],
})
createApp(App).use(router).mount('#app')
